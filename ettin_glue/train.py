"""One fine-tuning run: one model, one task, one learning rate, one seed.

Training recipe (taken from the ModernBERT GLUE code that the paper re-uses):
  * AdamW with betas (0.9, 0.98), eps 1e-6
  * decoupled weight decay in the style of MosaicML's DecoupledAdamW: every step each weight is
    multiplied by (1 - wd * lr_t / lr_peak).  It is NOT scaled by the learning rate itself, which is why
    values as small as 1e-5 make sense.  (PyTorch's own AdamW would multiply by lr * wd, about 5e-10.)
  * linear warm-up for 6 % of the steps, then linear decay to zero
  * bf16 autocast, max sequence length 256, no gradient clipping
The model is evaluated on the validation set after every epoch and the best epoch is kept.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import BETAS, EPS, TASKS, model_id
from .data import get_data, get_tokenizer, make_eval_loader, make_train_loader, pad_id_of
from .metrics import compute_task_metrics, selection_score
from .models import build_model, count_parameters, logits_of
from .utils import log, set_seed, versions, write_json_atomic


@dataclass
class RunSpec:
    arch: str
    size: str
    task: str
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int
    seed: int
    max_len: int = 256
    warmup_ratio: float = 0.06
    pooling: str = "mean"
    init_ckpt: str | None = None
    stage: str = "sweep"          # "sweep" (learning-rate search) or "seeds" (repeat of the best setting)

    @property
    def run_name(self) -> str:
        return f"lr{self.lr:g}_s{self.seed}"

    def out_dir(self, results_root: Path) -> Path:
        return Path(results_root) / f"{self.arch}-{self.size}" / self.task / self.stage / self.run_name


def lr_multiplier(step: int, warmup: int, total: int) -> float:
    """Linear warm-up then linear decay to zero (MosaicML `linear_decay_with_warmup`, alpha_f = 0)."""
    if warmup > 0 and step < warmup:
        return step / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


@torch.no_grad()
def evaluate(model, loaders: dict, task: str, device) -> dict:
    model.eval()
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    outputs = {}
    for label, loader in loaders.items():
        preds, labels = [], []
        for batch in loader:
            with amp:
                out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
            preds.append(logits_of(out).float().cpu())
            labels.append(batch["labels"])
        outputs[label] = (torch.cat(preds).numpy(), torch.cat(labels).numpy())
    return compute_task_metrics(task, outputs)


def run_one(spec: RunSpec, results_root: Path, device: torch.device, workers: int = 2,
            ckpt_path: Path | None = None, max_train: int | None = None,
            attn_implementation: str | None = None) -> dict:
    """Runs (or loads the finished result of) one fine-tuning run and returns its result dict.

    If `ckpt_path` is given, the weights of the best epoch are saved there (used for MNLI so that
    RTE, MRPC and STS-B can start from it).
    """
    out_dir = spec.out_dir(results_root)
    res_file = out_dir / "result.json"
    if res_file.exists():
        return json.loads(res_file.read_text())

    task = TASKS[spec.task]
    mid = model_id(spec.arch, spec.size)
    tag = f"{spec.arch}-{spec.size} {spec.task} lr={spec.lr:g} seed={spec.seed} [{spec.stage}]"
    log(f"START  {tag}  epochs={spec.epochs}")
    set_seed(spec.seed)

    tokenizer = get_tokenizer(mid)
    pad_id = pad_id_of(tokenizer)
    data = get_data(spec.task, tokenizer, mid, spec.max_len, max_train=max_train)
    train_loader = make_train_loader(data["train"], spec.batch_size, spec.seed, pad_id, task.regression, workers)
    eval_loaders = {k: make_eval_loader(v, 128, pad_id, task.regression) for k, v in data["eval"].items()}

    model = build_model(spec.arch, spec.size, task.num_labels, init_ckpt=spec.init_ckpt,
                        pooling=spec.pooling, attn_implementation=attn_implementation, log=log).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, betas=BETAS, eps=EPS, weight_decay=0.0,
                            fused=device.type == "cuda")
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * spec.epochs
    warmup_steps = int(round(spec.warmup_ratio * total_steps))
    log(f"       params={count_parameters(model) / 1e6:.1f}M  train={len(data['train'])}  "
        f"steps/epoch={steps_per_epoch}  total={total_steps}  warmup={warmup_steps}")

    history, best = [], {"score": -math.inf, "epoch": 0, "metrics": None, "state": None}
    step, diverged, t_start = 0, False, time.time()
    for epoch in range(1, spec.epochs + 1):
        model.train()
        t_epoch = time.time()
        loss_sum = torch.zeros((), device=device)
        n_batches = 0
        for batch in train_loader:
            mult = lr_multiplier(step, warmup_steps, total_steps)
            for g in opt.param_groups:
                g["lr"] = spec.lr * mult
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with amp:
                logits = logits_of(model(input_ids=ids, attention_mask=mask))
            logits = logits.float()
            if task.regression:
                loss = F.mse_loss(logits.squeeze(-1), labels)
            else:
                loss = F.cross_entropy(logits, labels)

            loss.backward()
            if spec.weight_decay > 0 and mult > 0:
                with torch.no_grad():
                    torch._foreach_mul_(params, 1.0 - mult * spec.weight_decay)
            opt.step()
            opt.zero_grad(set_to_none=True)

            loss_sum += loss.detach()
            n_batches += 1
            step += 1
            if step % 200 == 0 and not math.isfinite(loss.item()):
                diverged = True
                break
            if step % 2000 == 0:
                rate = step / (time.time() - t_start)
                log(f"       step {step}/{total_steps}  loss={loss.item():.4f}  {rate:.1f} it/s")
        if diverged:
            log(f"       DIVERGED (loss is NaN or inf) at step {step}; stopping this run")
            break

        train_loss = float(loss_sum.item() / max(1, n_batches))
        metrics = evaluate(model, eval_loaders, spec.task, device)
        score = selection_score(spec.task, metrics)
        history.append({"epoch": epoch, "train_loss": train_loss, "metrics": metrics, "score": score,
                        "epoch_seconds": time.time() - t_epoch})
        pretty = " ".join(f"{k}={v:.2f}" for k, v in metrics.items())
        log(f"       epoch {epoch}/{spec.epochs}  loss={train_loss:.4f}  {pretty}  score={score:.2f}  "
            f"({time.time() - t_epoch:.0f}s)")
        if score > best["score"]:
            best.update(score=score, epoch=epoch, metrics=metrics)
            if ckpt_path is not None:
                best["state"] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    saved = None
    if ckpt_path is not None and best["state"] is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(best["state"], tmp)
        os.replace(tmp, ckpt_path)
        saved = str(ckpt_path)

    result = {
        "spec": asdict(spec),
        "model_id": mid,
        "n_train": len(data["train"]),
        "steps": step,
        "history": history,
        "best_epoch": best["epoch"],
        "best_metrics": best["metrics"],
        "best_score": best["score"] if best["metrics"] is not None else None,
        "diverged": diverged,
        "train_seconds": time.time() - t_start,
        "ckpt": saved,
        "versions": versions(),
    }
    write_json_atomic(res_file, result)
    if best["metrics"] is not None:
        log(f"DONE   {tag}  best epoch {best['epoch']}  score={best['score']:.2f}  "
            f"({result['train_seconds'] / 60:.1f} min)")
    else:
        log(f"DONE   {tag}  no valid epoch")

    del model, opt, best, train_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
