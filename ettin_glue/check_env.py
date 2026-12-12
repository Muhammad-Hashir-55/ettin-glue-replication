"""Check the machine, optionally download everything, and look at the tokenizers.

    python -m ettin_glue.check_env                 # quick check (needs internet for the model test)
    python -m ettin_glue.check_env --download      # also download all 6 models and all 8 GLUE tasks
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time

import torch

from .config import ARCHS, SIZES, TASKS, model_id
from .data import get_data, get_tokenizer, pad_id_of
from .models import build_model, count_parameters, logits_of
from .utils import log, versions


def ok(msg):
    print(f"  [ok]   {msg}")


def warn(msg):
    print(f"  [warn] {msg}")


def check_machine():
    print("\n1. Machine")
    v = versions()
    print("  ", v)
    if sys.version_info < (3, 10):
        warn("Python 3.10 or newer is recommended")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        ok(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
        if torch.cuda.is_bf16_supported():
            ok("bf16 is supported (used for mixed precision)")
        else:
            warn("bf16 is NOT supported on this GPU; training will fall back to float32 autocast off and be slower")
        if p.total_memory / 2**30 < 5.5:
            warn("less than 6 GB of GPU memory: lower the batch size or max length if you see out-of-memory errors")
    else:
        warn("CUDA is not available. Training will run on the CPU and be far too slow for the real experiments.")
    free_gb = shutil.disk_usage(".").free / 2**30
    (ok if free_gb > 15 else warn)(f"free disk space here: {free_gb:.0f} GB (need about 15 GB for caches and checkpoints)")


def check_tokenizers():
    print("\n2. Tokenizers (how a sentence pair is encoded)")
    pair = ("A cat sat.", "A dog ran.")
    for arch in ARCHS:
        name = model_id(arch, "17m")
        tok = get_tokenizer(name)
        enc = tok(*pair)["input_ids"]
        single = tok(pair[0])["input_ids"]
        print(f"   {arch}: {tok.convert_ids_to_tokens(enc)}")
        print(f"          pad_token={tok.pad_token!r} (id {pad_id_of(tok)}), eos_token={tok.eos_token!r}")
        n_plain = len(tok(pair[0], add_special_tokens=False)["input_ids"]) + len(tok(pair[1], add_special_tokens=False)["input_ids"])
        if len(enc) <= n_plain + 1:
            warn(f"the {arch} tokenizer adds no separator between the two sentences of a pair. "
                 "Sentence-pair tasks would be hard to learn. Tell me and I will add a manual separator.")
        else:
            ok(f"{arch} tokenizer inserts special tokens for pairs ({len(enc)} tokens for {n_plain} word-piece tokens)")
        if len(single) >= 2:
            ok(f"{arch}: single sentence ends with {tok.convert_ids_to_tokens(single[-1])!r}")


def check_model_step(arch="encoder", size="17m"):
    print(f"\n3. One training step on ettin-{arch}-{size}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = get_tokenizer(model_id(arch, size))
    t0 = time.time()
    model = build_model(arch, size, num_labels=3, log=log).to(device)
    ok(f"loaded {count_parameters(model) / 1e6:.1f}M parameters in {time.time() - t0:.0f}s")
    batch = tok(["A cat sat on the mat."] * 8, ["A dog ran in the park."] * 8, padding=True, return_tensors="pt").to(device)
    labels = torch.zeros(8, dtype=torch.long, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = logits_of(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]))
    loss = torch.nn.functional.cross_entropy(out.float(), labels)
    loss.backward()
    ok(f"forward and backward work, loss = {loss.item():.3f} (one random draw on a fresh head; anything from 0.5 to 2.5 is normal here, "
       f"only nan or inf would be a problem)")
    if device.type == "cuda":
        ok(f"peak GPU memory in this tiny test: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


def download_everything(skip_models=False):
    print("\n4. Downloading models and datasets (cached for later runs)")
    if not skip_models:
        for arch in ARCHS:
            for size in SIZES:
                name = model_id(arch, size)
                get_tokenizer(name)
                m = build_model(arch, size, num_labels=2, log=log)
                ok(f"{name}: {count_parameters(m) / 1e6:.1f}M parameters")
                del m
    for task in TASKS:
        tok = get_tokenizer(model_id("encoder", "17m"))
        d = get_data(task, tok, model_id("encoder", "17m"), 256)
        sizes = {k: len(v) for k, v in d["eval"].items()}
        ok(f"{task}: train={len(d['train'])}, validation={sizes}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download all models and datasets")
    ap.add_argument("--skip-models", action="store_true", help="with --download, fetch only the datasets")
    a = ap.parse_args(argv)
    check_machine()
    check_tokenizers()
    check_model_step()
    if a.download:
        download_everything(a.skip_models)
    print("\nDone. If you saw no [warn] lines, you are ready.")


if __name__ == "__main__":
    main()
