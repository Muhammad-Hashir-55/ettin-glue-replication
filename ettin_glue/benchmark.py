"""Measure how long a training step takes on THIS machine, then use it to estimate total run times.

    python -m ettin_glue.benchmark                       # all 3 encoder sizes
    python -m ettin_glue.benchmark --arch decoder
    python -m ettin_glue.sweep plan --profile standard   # prints the estimates

The speed is measured on real MNLI batches (batch size 32, dynamic padding, bf16), so it is a fair
average for the NLI tasks.  CoLA and SST-2 have shorter sentences and run a little faster.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ARCHS, BETAS, EPS, SIZES, TASKS, model_id
from .data import get_data, get_tokenizer, make_train_loader, pad_id_of
from .models import build_model, logits_of
from .utils import log, read_json, write_json_atomic

ROOT = Path(__file__).resolve().parent.parent


def worst_case_memory(arch: str, size: str, batch_size: int, device, max_len: int = 256, eval_batch: int = 128) -> dict:
    """Memory of the hardest steps the real runs can meet, so an out-of-memory error cannot hit you hours into a run.

    * training: a full batch where every example has `max_len` tokens (longer than any real batch), with the optimizer step
    * evaluation: a batch of `eval_batch` examples with `max_len` tokens, without gradients
    """
    mid = model_id(arch, size)
    vocab = len(get_tokenizer(mid))
    cuda = device.type == "cuda"
    total_mb = torch.cuda.get_device_properties(device).total_memory / 2**20 if cuda else 0.0
    model = build_model(arch, size, 3, log=lambda *a, **k: None).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=BETAS, eps=EPS, fused=cuda)
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda)
    out = {"ok": True, "train_peak_mb": 0.0, "eval_peak_mb": 0.0, "total_mb": total_mb}
    try:
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(5, vocab - 5, (batch_size, max_len), device=device)
        y = torch.zeros(batch_size, dtype=torch.long, device=device)
        for _ in range(2):
            with amp:
                logits = logits_of(model(input_ids=ids, attention_mask=torch.ones_like(ids)))
            F.cross_entropy(logits.float(), y).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
            out["train_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        ids = torch.randint(5, vocab - 5, (eval_batch, max_len), device=device)
        with torch.no_grad(), amp:
            logits_of(model(input_ids=ids, attention_mask=torch.ones_like(ids)))
        if cuda:
            torch.cuda.synchronize()
            out["eval_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    except torch.cuda.OutOfMemoryError:
        out["ok"] = False
    del model, opt
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    peak = max(out["train_peak_mb"], out["eval_peak_mb"])
    if not out["ok"]:
        log(f"{arch}-{size}: OUT OF MEMORY in the worst-case step (batch {batch_size} x {max_len} tokens). "
            f"Lower Profile.batch_size in ettin_glue/config.py (for example to 16) and run this again.")
    elif cuda:
        pct = 100 * peak / total_mb
        flag = "ok" if pct < 85 else "TIGHT, consider a smaller batch size"
        log(f"{arch}-{size}: worst-case memory {peak:.0f} MB of {total_mb:.0f} MB ({pct:.0f}%): {flag}  "
            f"[train {out['train_peak_mb']:.0f} MB, eval {out['eval_peak_mb']:.0f} MB]")
    else:
        log(f"{arch}-{size}: worst-case step ran on the CPU (memory is only measured on a GPU)")
    return out


def bench_one(arch: str, size: str, steps: int, batch_size: int, device, workers: int) -> float:
    task = TASKS["mnli"]
    mid = model_id(arch, size)
    tok = get_tokenizer(mid)
    n = (steps + 25) * batch_size
    data = get_data("mnli", tok, mid, 256, max_train=n)
    loader = make_train_loader(data["train"], batch_size, 0, pad_id_of(tok), False, workers)
    model = build_model(arch, size, task.num_labels, log=log).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, betas=BETAS, eps=EPS, fused=device.type == "cuda")
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    done, t0 = 0, None
    for batch in loader:
        ids, mask, y = (batch[k].to(device) for k in ("input_ids", "attention_mask", "labels"))
        with amp:
            logits = logits_of(model(input_ids=ids, attention_mask=mask))
        loss = F.cross_entropy(logits.float(), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        done += 1
        if done == 15:                      # warm-up steps are not timed
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        if done >= 15 + steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / (done - 15)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    log(f"{arch}-{size}: {sec * 1000:.1f} ms/step  ({1 / sec:.1f} it/s), peak GPU memory {peak:.0f} MB")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return sec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, default="encoder")
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-memory-test", action="store_true", help="skip the worst-case memory test")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = a.results_dir / "benchmarks.json"
    bench = read_json(path) if path.exists() else {}
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    for size in a.sizes:
        mem = None if a.skip_memory_test else worst_case_memory(a.arch, size, a.batch_size, device)
        sec = bench_one(a.arch, size, a.steps, a.batch_size, device, a.workers)
        bench[f"{a.arch}-{size}"] = {"sec_per_step": sec, "gpu": gpu, "batch_size": a.batch_size}
        if mem is not None:
            bench[f"{a.arch}-{size}"]["worst_case_ok"] = mem["ok"]
        write_json_atomic(path, bench)
    print(f"\nSaved {path}. Now run:  python -m ettin_glue.sweep plan --profile standard")


if __name__ == "__main__":
    main()
