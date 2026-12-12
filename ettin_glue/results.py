"""Load finished runs and build the tables that go into the report."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import PAPER_ENCODER_GLUE, PAPER_MNLI, PAPER_TASK_ORDER, SIZES
from .metrics import CONVENTIONS, convention_score
from .utils import read_json


def load_runs(results_dir: Path) -> pd.DataFrame:
    """One row per finished run, with the metrics of its best epoch as columns."""
    rows = []
    for f in sorted(Path(results_dir).glob("*/*/*/*/result.json")):
        r = read_json(f)
        if r.get("best_metrics") is None:
            continue
        s = r["spec"]
        row = {
            "arch": s["arch"], "size": s["size"], "task": s["task"], "stage": s["stage"], "lr": s["lr"],
            "seed": s["seed"], "epochs": s["epochs"], "best_epoch": r["best_epoch"],
            "best_score": r["best_score"], "train_minutes": r["train_seconds"] / 60, "diverged": r.get("diverged", False),
        }
        row.update({f"m_{k}": v for k, v in r["best_metrics"].items()})
        row["_path"] = str(f)
        rows.append(row)
    return pd.DataFrame(rows)


def load_histories(results_dir: Path) -> pd.DataFrame:
    """One row per (run, epoch); used for learning-curve plots."""
    rows = []
    for f in sorted(Path(results_dir).glob("*/*/*/*/result.json")):
        r = read_json(f)
        s = r["spec"]
        for h in r.get("history", []):
            rows.append({"arch": s["arch"], "size": s["size"], "task": s["task"], "stage": s["stage"],
                         "lr": s["lr"], "seed": s["seed"], "epoch": h["epoch"], "train_loss": h["train_loss"],
                         "score": h["score"]})
    return pd.DataFrame(rows)


def _metrics_of(row) -> dict:
    return {k[2:]: row[k] for k in row.index if k.startswith("m_") and not pd.isna(row[k])}


def task_scores(df: pd.DataFrame, convention: str) -> pd.DataFrame:
    """Add a `score` column: the one-number score of each run under the chosen convention."""
    df = df.copy()
    df["score"] = [convention_score(convention, r["task"], _metrics_of(r)) for _, r in df.iterrows()]
    return df


def sweep_best_table(df: pd.DataFrame, arch: str, convention: str) -> pd.DataFrame:
    """Per model and task: the best learning-rate run of the sweep (the paper reports the best of its sweep)."""
    d = df[(df.arch == arch) & (df.stage == "sweep")]
    if d.empty:
        return pd.DataFrame()
    # choose the LR with the selection score used during training, then report it under `convention`
    idx = d.sort_values(["best_score", "lr"], ascending=[False, True]).groupby(["size", "task"]).head(1).index
    best = task_scores(d.loc[idx], convention)
    return best.pivot(index="size", columns="task", values="score")


def seed_table(df: pd.DataFrame, arch: str, convention: str):
    """Per model and task: mean and std over the seed runs of the best setting."""
    d = df[(df.arch == arch) & (df.stage == "seeds")]
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    d = task_scores(d, convention)
    g = d.groupby(["size", "task"])["score"]
    mean = g.mean().unstack("task")
    std = g.std(ddof=1).unstack("task")
    n = g.count().unstack("task")
    return mean, std, n


def add_avg(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    t = table.copy()
    cols = [c for c in PAPER_TASK_ORDER if c in t.columns]
    t = t[cols]
    t["avg"] = t[cols].mean(axis=1) if len(cols) == len(PAPER_TASK_ORDER) else np.nan
    return t


def paper_table() -> pd.DataFrame:
    return pd.DataFrame(PAPER_ENCODER_GLUE).T[PAPER_TASK_ORDER + ["avg"]]


def comparison(df: pd.DataFrame, convention: str = "modernbert", source: str = "seeds") -> pd.DataFrame:
    """Rows: size x {paper, ours, diff}.  `source` is "seeds" (mean over seeds, falls back to sweep)
    or "sweep" (best learning-rate run)."""
    paper = paper_table()
    sweep = sweep_best_table(df, "encoder", convention)
    seed_mean, _, _ = seed_table(df, "encoder", convention)
    ours = sweep.copy()
    if source == "seeds" and not seed_mean.empty:
        ours = seed_mean.combine_first(sweep)   # seed mean where available, otherwise the sweep value
    ours = add_avg(ours)
    out = []
    for size in SIZES:
        if size not in ours.index:
            continue
        o = ours.loc[size]
        p = paper.loc[size]
        out.append(pd.concat({"paper": p, "ours": o, "diff": o - p}, axis=1).T.assign(size=size))
    if not out:
        return pd.DataFrame()
    res = pd.concat(out)
    res.index.name = "row"
    return res.reset_index().set_index(["size", "row"])


def convention_comparison(df: pd.DataFrame, source: str = "seeds") -> pd.DataFrame:
    """GLUE average of each model under each convention, next to the paper's average."""
    rows = []
    for conv in CONVENTIONS:
        t = comparison(df, conv, source)
        if t.empty:
            continue
        for size in t.index.get_level_values("size").unique():
            ours_avg = t.loc[(size, "ours"), "avg"]
            rows.append({"size": size, "convention": conv, "ours_avg": ours_avg,
                         "paper_avg": PAPER_ENCODER_GLUE[size]["avg"], "diff": ours_avg - PAPER_ENCODER_GLUE[size]["avg"]})
    return pd.DataFrame(rows)


def checks(df: pd.DataFrame, convention: str = "modernbert", source: str = "seeds") -> dict:
    """The two success tests from the proposal."""
    t = comparison(df, convention, source)
    if t.empty:
        return {}
    avgs = {s: t.loc[(s, "ours"), "avg"] for s in t.index.get_level_values("size").unique()}
    out = {"avg_within_1_point": {s: bool(abs(t.loc[(s, "diff"), "avg"]) <= 1.0) for s in avgs}}
    if all(s in avgs for s in SIZES):
        out["ordering_17m<32m<68m"] = bool(avgs["17m"] < avgs["32m"] < avgs["68m"])
    return out


def encoder_vs_decoder_mnli(df: pd.DataFrame) -> pd.DataFrame:
    """MNLI matched accuracy of encoders and decoders (ours and the paper's)."""
    rows = []
    for size in SIZES:
        row = {"size": size}
        for arch in ("encoder", "decoder"):
            d = df[(df.arch == arch) & (df.task == "mnli") & (df["size"] == size)]
            seeds = d[d.stage == "seeds"]
            sweep = d[d.stage == "sweep"]
            if not seeds.empty:
                row[f"ours_{arch}"] = seeds["m_acc_m"].mean()
                row[f"ours_{arch}_std"] = seeds["m_acc_m"].std(ddof=1) if len(seeds) > 1 else np.nan
            elif not sweep.empty:
                row[f"ours_{arch}"] = sweep["m_acc_m"].max()
            row[f"paper_{arch}"] = PAPER_MNLI[arch][size]
        if "ours_encoder" in row and "ours_decoder" in row:
            row["ours_gap(enc-dec)"] = row["ours_encoder"] - row["ours_decoder"]
        row["paper_gap(enc-dec)"] = PAPER_MNLI["encoder"][size] - PAPER_MNLI["decoder"][size]
        rows.append(row)
    return pd.DataFrame(rows).set_index("size")
