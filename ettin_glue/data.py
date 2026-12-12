"""GLUE loading, tokenisation and batching.

* Data comes from the Hugging Face dataset `nyu-mll/glue`.  If the environment variable
  GLUE_LOCAL_DIR is set, each task is read from `<GLUE_LOCAL_DIR>/<task>` (a dataset saved with
  `DatasetDict.save_to_disk`).  The offline smoke test uses this.
* Sentences are tokenised once per (tokenizer, task) and cached in memory.  The Hugging Face
  `datasets` library also caches the result on disk, so restarts are fast.
* Batches are padded to the longest example in the batch (dynamic padding).  The ModernBERT code pads
  every example to 256 tokens; with an attention mask the results are the same, only faster.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import TASKS

_TOKENIZED_CACHE: dict = {}
_TOKENIZER_CACHE: dict = {}


def get_tokenizer(model_name: str):
    if model_name not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer

        _TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _TOKENIZER_CACHE[model_name]


def pad_id_of(tokenizer) -> int:
    for cand in (tokenizer.pad_token_id, tokenizer.eos_token_id, 0):
        if cand is not None:
            return int(cand)
    return 0


def _load_raw(task: str):
    from datasets import load_dataset, load_from_disk

    local = os.environ.get("GLUE_LOCAL_DIR")
    if local:
        return load_from_disk(str(Path(local) / task))
    return load_dataset("nyu-mll/glue", TASKS[task].hf_config)


def get_data(task: str, tokenizer, model_name: str, max_len: int, max_train: int | None = None) -> dict:
    """Returns {"train": Dataset, "eval": {label: Dataset}} with columns input_ids and label."""
    key = (model_name, task, max_len, max_train)
    if key in _TOKENIZED_CACHE:
        return _TOKENIZED_CACHE[key]

    spec = TASKS[task]
    raw = _load_raw(task)
    k1, k2 = spec.text_keys

    def tok(batch):
        enc = tokenizer(batch[k1], batch[k2] if k2 else None, truncation=True, max_length=max_len)
        return {"input_ids": enc["input_ids"]}

    def prep(ds, split_name):
        if max_train is not None and split_name == "train":
            ds = ds.select(range(min(max_train, len(ds))))
        drop = [c for c in ds.column_names if c != "label"]
        return ds.map(tok, batched=True, remove_columns=drop, desc=f"tokenize {task}/{split_name}")

    out = {"train": prep(raw["train"], "train"), "eval": {}}
    for label, split in spec.eval_splits.items():
        out["eval"][label] = prep(raw[split], split)
    _TOKENIZED_CACHE[key] = out
    return out


class PadCollator:
    """Pads input_ids to the longest example in the batch (right padding)."""

    def __init__(self, pad_id: int, regression: bool):
        self.pad_id = pad_id
        self.regression = regression

    def __call__(self, examples):
        lens = [len(e["input_ids"]) for e in examples]
        longest = max(lens)
        bsz = len(examples)
        ids = torch.full((bsz, longest), self.pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, longest), dtype=torch.long)
        for i, (e, n) in enumerate(zip(examples, lens)):
            ids[i, :n] = torch.as_tensor(e["input_ids"], dtype=torch.long)
            mask[i, :n] = 1
        dtype = torch.float32 if self.regression else torch.long
        labels = torch.tensor([e["label"] for e in examples], dtype=dtype)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def make_train_loader(ds, batch_size: int, seed: int, pad_id: int, regression: bool, workers: int = 2):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False,
        collate_fn=PadCollator(pad_id, regression), num_workers=workers,
        persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
    )


def make_eval_loader(ds, batch_size: int, pad_id: int, regression: bool):
    """Evaluation batches are sorted by length (much faster).  Metrics do not depend on the order."""
    lens = np.fromiter((len(x) for x in ds["input_ids"]), dtype=np.int64, count=len(ds))
    order = np.argsort(lens, kind="stable").tolist()
    return DataLoader(
        Subset(ds, order), batch_size=batch_size, shuffle=False,
        collate_fn=PadCollator(pad_id, regression), num_workers=0,
    )
