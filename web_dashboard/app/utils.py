"""Data loading utilities: reads result.json files from the results/ directory."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .config import (
    RESULTS_DIR, MODEL_SIZES, GLUE_TASKS, PAPER_TASK_ORDER,
    PAPER_ENCODER_GLUE, PAPER_MNLI,
)


def _display_score(task: str, metrics: dict[str, Any], convention: str = "modernbert") -> float | None:
    """Apply the selected score convention used by the generated project reports."""
    try:
        if task == "cola":
            return float(metrics["mcc"])
        if task in {"sst2", "qnli", "rte"}:
            return float(metrics["acc"])
        if task in {"mrpc", "qqp"} and convention == "modernbert":
            return (float(metrics["acc"]) + float(metrics["f1"])) / 2
        if task in {"mrpc", "qqp"} and convention == "f1":
            return float(metrics["f1"])
        if task in {"mrpc", "qqp"} and convention == "accuracy":
            return float(metrics["acc"])
        if task == "stsb":
            return float(metrics["spearman"])
        if task == "mnli":
            if convention in {"accuracy", "f1"}:
                return float(metrics["acc_m"])
            return (float(metrics["acc_m"]) + float(metrics["acc_mm"])) / 2
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_all_runs() -> list[dict[str, Any]]:
    """Load every finished run's result.json from results/<arch>-<size>/<task>/<stage>/lr*/result.json."""
    runs: list[dict[str, Any]] = []
    if not RESULTS_DIR.exists():
        return runs
    for result_file in RESULTS_DIR.glob("*/*/*/*/result.json"):
        r = _read_json(result_file)
        if r is None or r.get("best_metrics") is None:
            continue
        s = r["spec"]
        run = {
            "result_path": result_file.relative_to(RESULTS_DIR).as_posix(),
            "arch": s["arch"],
            "size": s["size"],
            "task": s["task"],
            "stage": s["stage"],
            "lr": s["lr"],
            "seed": s["seed"],
            "epochs": s["epochs"],
            "best_epoch": r.get("best_epoch"),
            "best_score": r.get("best_score"),
            "best_metrics": r.get("best_metrics"),
            "train_seconds": r.get("train_seconds", 0),
            "steps": r.get("steps", 0),
            "diverged": r.get("diverged", False),
            "model_id": r.get("model_id", ""),
        }
        runs.append(run)
    return runs


def get_comparison_data(convention: str = "modernbert") -> dict[str, Any]:
    """Build per-model comparison: paper vs ours (best sweep + seed mean)."""
    if convention not in {"modernbert", "accuracy", "f1"}:
        convention = "modernbert"
    runs = load_all_runs()
    encoder_runs = [r for r in runs if r["arch"] == "encoder"]
    result: dict[str, Any] = {"models": []}
    for size in MODEL_SIZES:
        size_runs = [r for r in encoder_runs if r["size"] == size]
        if not size_runs:
            continue
        model_data: dict[str, Any] = {
            "size": size,
            "paper": PAPER_ENCODER_GLUE[size],
            "tasks": [],
        }
        for task in PAPER_TASK_ORDER:
            task_runs = [r for r in size_runs if r["task"] == task]
            sweep_runs = [r for r in task_runs if r["stage"] == "sweep"]
            seed_runs = [r for r in task_runs if r["stage"] == "seeds"]
            best_sweep = max(sweep_runs, key=lambda r: (r["best_score"] or -math.inf)) if sweep_runs else None
            if seed_runs:
                scores = [
                    score for r in seed_runs
                    if (score := _display_score(task, r["best_metrics"], convention)) is not None
                ]
                seed_mean = sum(scores) / len(scores) if scores else None
                seed_std = (
                    math.sqrt(sum((x - seed_mean) ** 2 for x in scores) / (len(scores) - 1))
                    if scores and len(scores) > 1 else None
                )
            else:
                seed_mean = None
                seed_std = None
            paper_score = PAPER_ENCODER_GLUE[size][task]
            bs = _display_score(task, best_sweep["best_metrics"], convention) if best_sweep else None
            model_data["tasks"].append({
                "task": task,
                "paper_score": paper_score,
                "ours_best_sweep": bs,
                "ours_seed_mean": seed_mean,
                "ours_seed_std": seed_std,
                "diff_best": (bs - paper_score) if bs is not None else None,
                "diff_seed": (seed_mean - paper_score) if seed_mean is not None else None,
            })
        bs_vals = [t["ours_best_sweep"] for t in model_data["tasks"]]
        # Match the report: seed means where present, falling back task-by-task to the sweep row.
        sm_vals = [
            t["ours_seed_mean"] if t["ours_seed_mean"] is not None else t["ours_best_sweep"]
            for t in model_data["tasks"]
        ]
        model_data["ours_best_sweep_avg"] = (
            sum(bs_vals) / len(bs_vals) if bs_vals and all(x is not None for x in bs_vals) else None
        )
        model_data["ours_seed_mean_avg"] = (
            sum(sm_vals) / len(sm_vals) if sm_vals and all(x is not None for x in sm_vals) else None
        )
        result["models"].append(model_data)
    return result


def get_mnli_encoder_decoder() -> list[dict[str, Any]]:
    """Build MNLI encoder vs decoder comparison per size."""
    runs = load_all_runs()
    result: list[dict[str, Any]] = []
    for size in MODEL_SIZES:
        enc_runs = [r for r in runs if r["arch"] == "encoder" and r["size"] == size and r["task"] == "mnli"]
        enc_seeds = [r for r in enc_runs if r["stage"] == "seeds"]
        enc_sweep = [r for r in enc_runs if r["stage"] == "sweep"]
        if enc_seeds:
            scores = [r["best_metrics"].get("acc_m") for r in enc_seeds if r["best_metrics"].get("acc_m") is not None]
            enc_score = sum(scores) / len(scores) if scores else None
        elif enc_sweep:
            best = max(enc_sweep, key=lambda r: r["best_score"] or -math.inf)
            enc_score = best["best_metrics"].get("acc_m")
        else:
            enc_score = None
        dec_runs = [r for r in runs if r["arch"] == "decoder" and r["size"] == size and r["task"] == "mnli"]
        dec_seeds = [r for r in dec_runs if r["stage"] == "seeds"]
        dec_sweep = [r for r in dec_runs if r["stage"] == "sweep"]
        if dec_seeds:
            scores = [r["best_metrics"].get("acc_m") for r in dec_seeds if r["best_metrics"].get("acc_m") is not None]
            dec_score = sum(scores) / len(scores) if scores else None
        elif dec_sweep:
            best = max(dec_sweep, key=lambda r: r["best_score"] or -math.inf)
            dec_score = best["best_metrics"].get("acc_m")
        else:
            dec_score = None
        paper_enc = PAPER_MNLI["encoder"][size]
        paper_dec = PAPER_MNLI["decoder"][size]
        result.append({
            "size": size,
            "encoder_score": enc_score,
            "decoder_score": dec_score,
            "gap_ours": (enc_score - dec_score) if (enc_score is not None and dec_score is not None) else None,
            "gap_paper": paper_enc - paper_dec,
            "paper_encoder": paper_enc,
            "paper_decoder": paper_dec,
        })
    return result


def get_all_runs_table() -> list[dict[str, Any]]:
    """Flattened table of all runs for the reproducibility explorer."""
    runs = load_all_runs()
    table: list[dict[str, Any]] = []
    for r in runs:
        table.append({
            "arch": r["arch"],
            "size": r["size"],
            "task": r["task"],
            "stage": r["stage"],
            "lr": r["lr"],
            "seed": r["seed"],
            "best_epoch": r["best_epoch"],
            "best_score": r["best_score"],
            "train_minutes": round(r["train_seconds"] / 60, 2) if r["train_seconds"] else 0,
            "diverged": r["diverged"],
            "model_id": r["model_id"],
            "result_path": r["result_path"],
        })
    return table


def get_task_data_for_inference(task: str, size: str = "68m") -> dict[str, Any] | None:
    """Get the best model info for a task/size for inference."""
    runs = load_all_runs()
    task_runs = [r for r in runs if r["arch"] == "encoder" and r["size"] == size and r["task"] == task]
    if not task_runs:
        return None
    sweep = [r for r in task_runs if r["stage"] == "sweep"]
    best = max(sweep, key=lambda r: r["best_score"] or -math.inf) if sweep else None
    return {
        "task": task,
        "size": size,
        "best_lr": best["lr"] if best else None,
        "best_score": best["best_score"] if best else None,
        "model_id": best["model_id"] if best else "",
    }


TASK_LABELS = {
    "cola": "CoLA (Corpus of Linguistic Acceptability)",
    "sst2": "SST-2 (Stanford Sentiment Treebank)",
    "mrpc": "MRPC (Microsoft Research Paraphrase Corpus)",
    "stsb": "STS-B (Semantic Textual Similarity Benchmark)",
    "qqp": "QQP (Quora Question Pairs)",
    "mnli": "MNLI (Multi-Genre NLI)",
    "qnli": "QNLI (Question NLI)",
    "rte": "RTE (Recognizing Textual Entailment)",
}

PAIR_TASKS = {"mrpc", "qqp", "mnli", "qnli", "rte"}
SINGLE_TASKS = {"cola", "sst2", "stsb"}
