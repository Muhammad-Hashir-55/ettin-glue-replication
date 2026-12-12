"""Show how far the experiments are.

    python -m ettin_glue.progress --profile standard
    python -m ettin_glue.progress --profile standard --arch decoder --tasks mnli
    watch -n 60 python -m ettin_glue.progress        # refresh every minute

Each cell reads  done/expected  runs.  "sweep" is the learning-rate search, "seeds" the repeats of the best setting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import ARCHS, PROFILES, RUN_ORDER, SIZES
from .utils import fmt_hours, read_json

ROOT = Path(__file__).resolve().parent.parent


def progress_table(results_dir: Path, profile: str = "standard", arch: str = "encoder",
                   sizes=SIZES, tasks=None, n_seeds: int | None = None) -> pd.DataFrame:
    prof = PROFILES[profile]
    tasks = tasks or (list(RUN_ORDER) if arch == "encoder" else ["mnli"])
    rows = {}
    for task in [t for t in RUN_ORDER if t in tasks]:
        row = {}
        for size in sizes:
            base = Path(results_dir) / f"{arch}-{size}" / task
            n_sweep = len(list((base / "sweep").glob("*/result.json")))
            n_seed = len(list((base / "seeds").glob("*/result.json")))
            exp_seed = n_seeds if n_seeds is not None else prof.seeds_per_task[task]
            row[f"{size} sweep"] = f"{n_sweep}/{len(prof.lrs)}"
            row[f"{size} seeds"] = f"{n_seed}/{exp_seed}"
        rows[task] = row
    return pd.DataFrame(rows).T


def total_time(results_dir: Path) -> str:
    secs = 0.0
    for f in Path(results_dir).glob("*/*/*/*/result.json"):
        secs += read_json(f).get("train_seconds", 0.0)
    return fmt_hours(secs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="standard")
    ap.add_argument("--arch", choices=ARCHS, default="encoder")
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    a = ap.parse_args(argv)
    t = progress_table(a.results_dir, a.profile, a.arch, a.sizes, a.tasks, a.n_seeds)
    print(t.to_string())
    print(f"\ntraining time used so far: {total_time(a.results_dir)}")


if __name__ == "__main__":
    main()
