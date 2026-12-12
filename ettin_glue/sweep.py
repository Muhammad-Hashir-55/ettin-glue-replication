"""Experiment runner.

    python -m ettin_glue.sweep plan   --sizes 17m 32m 68m --profile standard
    python -m ettin_glue.sweep sweep  --sizes 17m          --profile standard     # stage 1: learning-rate search
    python -m ettin_glue.sweep seeds  --sizes 17m          --profile standard     # stage 2: repeat the best setting
    python -m ettin_glue.sweep all    --sizes 17m 32m 68m  --profile standard     # stage 1 then stage 2

    # Extension: the paired decoders on MNLI
    python -m ettin_glue.sweep all --arch decoder --sizes 17m 32m 68m --tasks mnli

Every finished run writes `results/<arch>-<size>/<task>/<stage>/lr<LR>_s<SEED>/result.json`.
Finished runs are skipped, so the script can be stopped (Ctrl+C) and started again at any time.

Order inside one model: CoLA, MNLI, RTE, MRPC, STS-B, SST-2, QNLI, QQP.
RTE, MRPC and STS-B start from the best MNLI checkpoint, so MNLI is run before them.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import shutil
from pathlib import Path

import torch

from .config import ARCHS, PROFILES, RUN_ORDER, SIZES, TASKS, Profile
from .train import RunSpec, run_one
from .utils import fmt_hours, log, read_json, write_json_atomic

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------
# paths and bookkeeping
# --------------------------------------------------------------------------------------
def ckpt_dir(ckpt_root: Path, arch: str, size: str) -> Path:
    return Path(ckpt_root) / f"{arch}-{size}"


def mnli_best_path(ckpt_root: Path, arch: str, size: str) -> Path:
    return ckpt_dir(ckpt_root, arch, size) / "mnli_best.pt"


def sweep_results(results_root: Path, arch: str, size: str, task: str) -> list[dict]:
    d = Path(results_root) / f"{arch}-{size}" / task / "sweep"
    out = []
    if d.exists():
        for f in sorted(d.glob("*/result.json")):
            r = read_json(f)
            if r.get("best_score") is not None:
                out.append(r)
    return out


def best_sweep_run(results_root: Path, arch: str, size: str, task: str) -> dict | None:
    runs = sweep_results(results_root, arch, size, task)
    if not runs:
        return None
    # highest score; ties go to the smaller learning rate
    return sorted(runs, key=lambda r: (-r["best_score"], r["spec"]["lr"]))[0]


def finalize_mnli(results_root: Path, ckpt_root: Path, arch: str, size: str, keep_all: bool) -> Path | None:
    """Pick the best MNLI run of the learning-rate sweep and keep only its checkpoint."""
    best = best_sweep_run(results_root, arch, size, "mnli")
    if best is None:
        return None
    d = ckpt_dir(ckpt_root, arch, size)
    dst = mnli_best_path(ckpt_root, arch, size)
    spec = best["spec"]
    run_name = f"lr{spec['lr']:g}_s{spec['seed']}"
    src = d / f"mnli_{run_name}.pt"
    info_path = d / "mnli_best.json"
    info = {"run": run_name, "lr": spec["lr"], "best_epoch": best["best_epoch"], "score": best["best_score"]}
    if src.exists():
        shutil.copyfile(src, dst)
        write_json_atomic(info_path, info)
    elif not dst.exists():
        log(f"WARNING: no MNLI checkpoint found for {arch}-{size} (expected {src}). Re-run the MNLI sweep.")
        return None
    elif info_path.exists() and read_json(info_path)["run"] != run_name:
        log(f"WARNING: best MNLI run is now {run_name} but its checkpoint is gone; keeping the older "
            f"{read_json(info_path)['run']} checkpoint for RTE/MRPC/STS-B.")
    if not keep_all:
        for p in d.glob("mnli_lr*.pt"):
            p.unlink()
    return dst


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------
def make_spec(args, prof: Profile, arch, size, task, lr, seed, stage, init_ckpt, epochs=None) -> RunSpec:
    return RunSpec(
        arch=arch, size=size, task=task, lr=lr, weight_decay=prof.weight_decay, batch_size=prof.batch_size,
        epochs=epochs if epochs is not None else prof.epochs[task], seed=seed, max_len=prof.max_len,
        warmup_ratio=prof.warmup_ratio, pooling=args.pooling, init_ckpt=init_ckpt, stage=stage)


def init_ckpt_for(args, arch, size, task) -> str | None:
    if arch != "encoder" or not TASKS[task].needs_mnli_init:
        return None
    p = mnli_best_path(args.ckpt_dir, arch, size)
    if not p.exists():
        raise SystemExit(f"{task.upper()} starts from the best MNLI checkpoint, but {p} does not exist.\n"
                         f"Run the MNLI sweep first:  python -m ettin_glue.sweep sweep --sizes {size} --tasks mnli")
    return str(p)


def stage_sweep(args, prof, device):
    for size in args.sizes:
        for arch in [args.arch]:
            tasks = [t for t in RUN_ORDER if t in args.tasks]
            log(f"=== SWEEP {arch}-{size}: tasks {tasks}, learning rates {list(prof.lrs)}")
            for task in tasks:
                init = init_ckpt_for(args, arch, size, task)
                is_mnli_enc = arch == "encoder" and task == "mnli"
                for lr in prof.lrs:
                    spec = make_spec(args, prof, arch, size, task, lr, prof.sweep_seed, "sweep", init)
                    ckpt = ckpt_dir(args.ckpt_dir, arch, size) / f"mnli_{spec.run_name}.pt" if is_mnli_enc else None
                    if is_mnli_enc and (spec.out_dir(args.results_dir) / "result.json").exists() \
                            and not (ckpt.exists() or mnli_best_path(args.ckpt_dir, arch, size).exists()):
                        log(f"       {spec.run_name}: result exists but checkpoint is missing, re-running")
                        (spec.out_dir(args.results_dir) / "result.json").unlink()
                    run_one(spec, args.results_dir, device, workers=args.workers, ckpt_path=ckpt,
                            max_train=args.max_train, attn_implementation=args.attn)
                if is_mnli_enc:
                    p = finalize_mnli(args.results_dir, args.ckpt_dir, arch, size, args.keep_all_ckpts)
                    if p:
                        info = read_json(p.parent / "mnli_best.json")
                        log(f"       best MNLI run: {info['run']} (epoch {info['best_epoch']}, score {info['score']:.2f})")


def stage_seeds(args, prof, device):
    for size in args.sizes:
        arch = args.arch
        tasks = [t for t in RUN_ORDER if t in args.tasks]
        log(f"=== SEEDS {arch}-{size}: tasks {tasks}")
        for task in tasks:
            best = best_sweep_run(args.results_dir, arch, size, task)
            if best is None:
                log(f"       {task}: no sweep results yet, skipping")
                continue
            n = args.n_seeds if args.n_seeds is not None else prof.seeds_per_task[task]
            init = init_ckpt_for(args, arch, size, task)
            b = best["spec"]
            log(f"       {task}: best sweep setting lr={b['lr']:g}, epochs={b['epochs']} -> running {n} seeds")
            for seed in prof.seed_pool[:n]:
                spec = make_spec(args, prof, arch, size, task, b["lr"], seed, "seeds", init, epochs=b["epochs"])
                run_one(spec, args.results_dir, device, workers=args.workers,
                        max_train=args.max_train, attn_implementation=args.attn)


# --------------------------------------------------------------------------------------
# planning (time estimates)
# --------------------------------------------------------------------------------------
def stage_plan(args, prof):
    bench = {}
    bpath = Path(args.results_dir) / "benchmarks.json"
    if bpath.exists():
        bench = read_json(bpath)
    print(f"\nProfile '{prof.name}': {prof.description}")
    print(f"learning rates {list(prof.lrs)}, weight decay {prof.weight_decay}, batch size {prof.batch_size}, "
          f"max length {prof.max_len}")
    print(f"epochs: {prof.epochs}")
    print(f"seeds in stage 2: {prof.seeds_per_task}\n")
    if not bench:
        print("No benchmark found. Run  python -m ettin_glue.benchmark  to get time estimates "
              "(only step counts are shown below).\n")
    grand = 0.0
    for size in args.sizes:
        key = f"{args.arch}-{size}"
        sps = bench.get(key, {}).get("sec_per_step")
        print(f"--- {key}" + (f"  ({sps * 1000:.0f} ms/step measured)" if sps else ""))
        print(f"{'task':6} {'epochs':>6} {'steps/run':>10} {'sweep runs':>10} {'seed runs':>9} {'sweep':>8} {'seeds':>8}")
        tot = 0.0
        for task in [t for t in RUN_ORDER if t in args.tasks]:
            spec = TASKS[task]
            ep = prof.epochs[task]
            spr = math.ceil(spec.n_train / prof.batch_size) * ep
            n_seeds = args.n_seeds if args.n_seeds is not None else prof.seeds_per_task[task]
            t_sweep = spr * len(prof.lrs) * sps * 1.05 if sps else None
            t_seed = spr * n_seeds * sps * 1.05 if sps else None
            if sps:
                tot += t_sweep + t_seed
            print(f"{task:6} {ep:>6} {spr:>10} {len(prof.lrs):>10} {n_seeds:>9} "
                  f"{fmt_hours(t_sweep) if sps else '-':>8} {fmt_hours(t_seed) if sps else '-':>8}")
        if sps:
            print(f"total for {key}: about {fmt_hours(tot)}\n")
            grand += tot
    if grand:
        print(f"GRAND TOTAL (all listed models): about {fmt_hours(grand)}")


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------
def parse_kv(items, cast):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = cast(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "sweep", "seeds", "all"])
    ap.add_argument("--arch", choices=ARCHS, default="encoder")
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--tasks", nargs="+", default=None, help="default: all 8 tasks (encoder) or mnli (decoder)")
    ap.add_argument("--profile", choices=list(PROFILES), default="standard")
    ap.add_argument("--lrs", nargs="+", type=float, default=None, help="override the learning-rate list")
    ap.add_argument("--epochs", nargs="+", default=None, metavar="TASK=N", help="override epochs, e.g. qqp=2 mnli=3")
    ap.add_argument("--n-seeds", type=int, default=None, help="seeds per task in stage 2 (overrides the profile)")
    ap.add_argument("--pooling", default="mean", choices=["mean", "cls"], help="encoder pooling")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--keep-all-ckpts", action="store_true", help="keep the MNLI checkpoint of every learning rate")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")
    ap.add_argument("--max-train", type=int, default=None, help="debug: use only the first N training examples")
    ap.add_argument("--attn", default=None, help="attention implementation: sdpa, eager or flash_attention_2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.tasks is None:
        args.tasks = list(RUN_ORDER) if args.arch == "encoder" else ["mnli"]
    for t in args.tasks:
        if t not in TASKS:
            raise SystemExit(f"unknown task {t}; choose from {list(TASKS)}")

    prof = PROFILES[args.profile]
    changes = {}
    if args.lrs:
        changes["lrs"] = tuple(args.lrs)
    if args.epochs:
        changes["epochs"] = {**prof.epochs, **parse_kv(args.epochs, int)}
    if changes:
        prof = dataclasses.replace(prof, **changes)

    args.results_dir = Path(args.results_dir)
    args.ckpt_dir = Path(args.ckpt_dir)
    device = torch.device(args.device)

    if args.stage == "plan":
        stage_plan(args, prof)
        return
    log(f"profile={prof.name} arch={args.arch} sizes={args.sizes} tasks={args.tasks} device={device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    if args.stage in ("sweep", "all"):
        stage_sweep(args, prof, device)
    if args.stage in ("seeds", "all"):
        stage_seeds(args, prof, device)
    log("finished")


if __name__ == "__main__":
    main()
