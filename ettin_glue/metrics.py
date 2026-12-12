"""GLUE metrics and the different ways of turning them into ONE score per task.

The paper prints one number per task but does not say which metric it is.  The ModernBERT
GLUE code that the paper re-uses averages every metric a task reports (for example
MRPC = mean(accuracy, F1), MNLI = mean(matched, mismatched)).  We therefore record every
metric and let the report compare several "conventions" against the paper.

All scores are in percent (0 to 100).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, matthews_corrcoef


def _safe(x: float) -> float:
    x = float(x)
    return 0.0 if np.isnan(x) else x


def metrics_for_split(task: str, preds: np.ndarray, labels: np.ndarray) -> dict:
    """preds: logits [N, C] (classification) or [N] / [N, 1] (STS-B regression)."""
    if task == "stsb":
        p = np.asarray(preds, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        return {"pearson": _safe(pearsonr(p, y)[0]) * 100, "spearman": _safe(spearmanr(p, y)[0]) * 100}

    y = np.asarray(labels).reshape(-1)
    yhat = np.asarray(preds).argmax(axis=-1)
    out = {"acc": float((yhat == y).mean()) * 100}
    if task == "cola":
        out["mcc"] = _safe(matthews_corrcoef(y, yhat)) * 100
    if task in ("mrpc", "qqp"):
        out["f1"] = _safe(f1_score(y, yhat, pos_label=1, zero_division=0)) * 100
    return out


def compute_task_metrics(task: str, split_outputs: dict) -> dict:
    """split_outputs maps eval label -> (preds, labels).  Returns one flat metric dict."""
    if task == "mnli":
        m = metrics_for_split(task, *split_outputs["m"])["acc"]
        mm = metrics_for_split(task, *split_outputs["mm"])["acc"]
        return {"acc_m": m, "acc_mm": mm}
    return metrics_for_split(task, *split_outputs[""])


# --------------------------------------------------------------------------------------
# One number per task
# --------------------------------------------------------------------------------------
def _mean(*xs):
    return float(np.mean(xs))


# Each convention maps a task to a function(metrics) -> score.
CONVENTIONS = {
    # What the ModernBERT GLUE code reports (mean of all metrics a task has).
    "modernbert": {
        "cola": lambda m: m["mcc"],
        "sst2": lambda m: m["acc"],
        "mrpc": lambda m: _mean(m["acc"], m["f1"]),
        "stsb": lambda m: m["spearman"],
        "qqp": lambda m: _mean(m["acc"], m["f1"]),
        "mnli": lambda m: _mean(m["acc_m"], m["acc_mm"]),
        "qnli": lambda m: m["acc"],
        "rte": lambda m: m["acc"],
    },
    # Accuracy everywhere it exists, matched MNLI only, Spearman for STS-B.
    "accuracy": {
        "cola": lambda m: m["mcc"],
        "sst2": lambda m: m["acc"],
        "mrpc": lambda m: m["acc"],
        "stsb": lambda m: m["spearman"],
        "qqp": lambda m: m["acc"],
        "mnli": lambda m: m["acc_m"],
        "qnli": lambda m: m["acc"],
        "rte": lambda m: m["acc"],
    },
    # Like "accuracy" but F1 for MRPC and QQP (the classic BERT-paper choice).
    "f1": {
        "cola": lambda m: m["mcc"],
        "sst2": lambda m: m["acc"],
        "mrpc": lambda m: m["f1"],
        "stsb": lambda m: m["spearman"],
        "qqp": lambda m: m["f1"],
        "mnli": lambda m: m["acc_m"],
        "qnli": lambda m: m["acc"],
        "rte": lambda m: m["acc"],
    },
}

# Metric used inside training to choose the best epoch and the best learning rate.
SELECTION_CONVENTION = "modernbert"


def convention_score(convention: str, task: str, metrics: dict) -> float:
    return float(CONVENTIONS[convention][task](metrics))


def selection_score(task: str, metrics: dict) -> float:
    return convention_score(SELECTION_CONVENTION, task, metrics)
