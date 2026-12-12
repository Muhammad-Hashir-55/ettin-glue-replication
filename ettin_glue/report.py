"""Turn finished runs into tables (Markdown, CSV, LaTeX) and figures.

    python -m ettin_glue.report                      # reads results/, writes results/report/
    python -m ettin_glue.report --convention accuracy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PAPER_ENCODER_GLUE, PAPER_TASK_ORDER, SIZES
from .results import (add_avg, checks, comparison, convention_comparison, encoder_vs_decoder_mnli, load_histories,
                      load_runs, seed_table, sweep_best_table, task_scores)

NICE = {"cola": "CoLA", "sst2": "SST-2", "mrpc": "MRPC", "stsb": "STS-B", "qqp": "QQP", "mnli": "MNLI",
        "qnli": "QNLI", "rte": "RTE", "avg": "Avg"}


def md_table(df: pd.DataFrame, fmt: str = "{:.1f}") -> str:
    if df is None or df.empty:
        return "_no data yet_\n"
    d = df.copy()
    d.columns = [NICE.get(c, str(c)) for c in d.columns]
    idx_names = [n or "" for n in d.index.names]
    head = idx_names + list(d.columns)
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for idx, row in d.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        cells = [str(i) for i in idx]
        for v in row:
            if isinstance(v, str):
                cells.append(v)
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("-")
            else:
                cells.append(fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def mean_std_strings(mean: pd.DataFrame, std: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    out = mean.copy().astype(object)
    for s in mean.index:
        for t in mean.columns:
            m, sd, k = mean.loc[s, t], std.loc[s, t], n.loc[s, t]
            out.loc[s, t] = "-" if pd.isna(m) else (f"{m:.1f}" if k < 2 or pd.isna(sd) else f"{m:.1f} ± {sd:.1f}")
    return out


def main_table(df: pd.DataFrame, convention: str) -> pd.DataFrame:
    """Paper / ours (sweep best) / ours (seed mean ± std) in one table per model size."""
    paper = pd.DataFrame(PAPER_ENCODER_GLUE).T[PAPER_TASK_ORDER + ["avg"]]
    sweep = add_avg(sweep_best_table(df, "encoder", convention))
    mean, std, n = seed_table(df, "encoder", convention)
    mean_avg = add_avg(mean) if not mean.empty else mean
    rows = []
    for size in SIZES:
        rows.append(("paper", size, paper.loc[size].map(lambda v: f"{v:.1f}")))
        if not sweep.empty and size in sweep.index:
            rows.append(("ours: best of LR sweep", size, sweep.loc[size].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}")))
        if not mean.empty and size in mean.index:
            cells = {}
            for t in PAPER_TASK_ORDER:
                if t in mean.columns and not pd.isna(mean.loc[size, t]):
                    m, sd, k = mean.loc[size, t], std.loc[size, t], n.loc[size, t]
                    cells[t] = f"{m:.1f}" if (k < 2 or pd.isna(sd)) else f"{m:.1f} ± {sd:.1f}"
                else:
                    cells[t] = "-"
            avg = mean_avg.loc[size, "avg"] if "avg" in mean_avg.columns else np.nan
            cells["avg"] = "-" if pd.isna(avg) else f"{avg:.1f}"
            rows.append(("ours: mean ± std over seeds", size, pd.Series(cells)))
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame([r[2] for r in rows], index=pd.MultiIndex.from_tuples([(r[1], r[0]) for r in rows], names=["size", "row"]))
    return t[PAPER_TASK_ORDER + ["avg"]]


def latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = [NICE.get(c, c) for c in df.columns]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\hline",
             "Model & Row & " + " & ".join(cols) + r" \\", r"\hline"]
    last = None
    for (size, row), vals in df.iterrows():
        name = f"Ettin-Enc-{size}" if size != last else ""
        last = size
        cells = [str(v).replace("±", r"$\pm$") for v in vals]
        lines.append(f"{name} & {row} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def analysis_notes(df: pd.DataFrame, convention: str) -> str:
    """Plain-language bullets that you can adapt for the report."""
    t = comparison(df, convention, "seeds")
    if t.empty:
        return "_no data yet_\n"
    lines = []
    for size in t.index.get_level_values("size").unique():
        diff = t.loc[(size, "diff")].drop("avg", errors="ignore").dropna()
        if diff.empty:
            continue
        worst = diff.abs().sort_values(ascending=False).head(3).index.tolist()
        avg = t.loc[(size, "diff"), "avg"]
        avg_txt = "" if pd.isna(avg) else f" The GLUE average differs by {avg:+.1f} points."
        lines.append(f"- **{size}**:{avg_txt} Largest task gaps: "
                     + ", ".join(f"{NICE[w]} ({diff[w]:+.1f})" for w in worst) + ".")
    small = [NICE[t_] for t_ in ("cola", "mrpc", "rte")]
    lines.append(f"- Small tasks ({', '.join(small)}) are the most seed sensitive; compare their gaps with the "
                 "standard deviations in the seed table before blaming the setup.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_ours_vs_paper(df, convention, out: Path):
    plt = _plt()
    t = comparison(df, convention, "seeds")
    if t.empty:
        return None
    sizes = list(t.index.get_level_values("size").unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 3.8), squeeze=False, sharey=True)
    cols = PAPER_TASK_ORDER + ["avg"]
    x = np.arange(len(cols))
    for ax, size in zip(axes[0], sizes):
        ax.bar(x - 0.2, t.loc[(size, "paper"), cols].astype(float), 0.4, label="paper")
        ax.bar(x + 0.2, t.loc[(size, "ours"), cols].astype(float), 0.4, label="ours")
        ax.set_xticks(x)
        ax.set_xticklabels([NICE[c] for c in cols], rotation=45, ha="right")
        ax.set_title(f"Ettin-Enc-{size}")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("score")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_lr_sensitivity(df, convention, out: Path):
    plt = _plt()
    d = df[(df.arch == "encoder") & (df.stage == "sweep")]
    if d.empty:
        return None
    d = task_scores(d, convention)
    sizes = [s for s in SIZES if s in set(d["size"])]
    tasks = [t for t in PAPER_TASK_ORDER if t in set(d["task"])]
    fig, axes = plt.subplots(len(tasks), len(sizes), figsize=(3.6 * len(sizes), 2.2 * len(tasks)), squeeze=False)
    for i, task in enumerate(tasks):
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            g = d[(d.task == task) & (d["size"] == size)].sort_values("lr")
            ax.plot(g["lr"], g["score"], "o-")
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(NICE[task])
            if i == 0:
                ax.set_title(f"{size}")
            if i == len(tasks) - 1:
                ax.set_xlabel("learning rate")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_mnli_enc_dec(df, out: Path):
    plt = _plt()
    t = encoder_vs_decoder_mnli(df)
    if t.empty or "ours_encoder" not in t.columns:
        return None
    sizes = list(t.index)
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    w = 0.2
    ax.bar(x - 1.5 * w, t["paper_encoder"], w, label="paper encoder")
    ax.bar(x - 0.5 * w, t["ours_encoder"], w, label="ours encoder")
    ax.bar(x + 0.5 * w, t["paper_decoder"], w, label="paper decoder")
    if "ours_decoder" in t.columns:
        ax.bar(x + 1.5 * w, t["ours_decoder"], w, label="ours decoder")
    ax.set_xticks(x)
    ax.set_xticklabels(sizes)
    ax.set_ylabel("MNLI matched accuracy")
    lo = np.nanmin(t[[c for c in t.columns if c.startswith(("paper_", "ours_")) and "gap" not in c and "std" not in c]].values)
    ax.set_ylim(max(0, lo - 5), None)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_curves(hist: pd.DataFrame, out: Path):
    plt = _plt()
    h = hist[(hist.arch == "encoder") & (hist.stage == "sweep")]
    if h.empty:
        return None
    sizes = [s for s in SIZES if s in set(h["size"])]
    tasks = [t for t in ("mnli", "sst2", "qnli", "qqp") if t in set(h["task"])]
    if not tasks:
        return None
    fig, axes = plt.subplots(len(tasks), len(sizes), figsize=(3.6 * len(sizes), 2.4 * len(tasks)), squeeze=False)
    for i, task in enumerate(tasks):
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            for lr, g in h[(h.task == task) & (h["size"] == size)].groupby("lr"):
                g = g.sort_values("epoch")
                ax.plot(g["epoch"], g["score"], "o-", label=f"{lr:g}")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(NICE[task] + " score")
            if i == 0:
                ax.set_title(size)
            if i == len(tasks) - 1:
                ax.set_xlabel("epoch")
    axes[0][-1].legend(fontsize=7, title="lr")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
def make_report(results_dir: Path, out_dir: Path, convention: str = "modernbert") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_runs(results_dir)
    if df.empty:
        raise SystemExit(f"No finished runs found under {results_dir}")
    hist = load_histories(results_dir)

    main = main_table(df, convention)
    conv = convention_comparison(df)
    chk = checks(df, convention)
    dec = encoder_vs_decoder_mnli(df)

    main.to_csv(out_dir / "main_table.csv")
    conv.to_csv(out_dir / "convention_comparison.csv", index=False)
    dec.to_csv(out_dir / "mnli_encoder_vs_decoder.csv")
    df.drop(columns=["_path"]).to_csv(out_dir / "all_runs.csv", index=False)

    # sweep detail: every learning rate, every task
    sweep_detail = task_scores(df[df.stage == "sweep"], convention)[["arch", "size", "task", "lr", "epochs", "best_epoch", "score", "train_minutes"]]
    sweep_detail.sort_values(["arch", "size", "task", "lr"]).to_csv(out_dir / "sweep_detail.csv", index=False)

    md = [f"# Results (convention: `{convention}`)\n",
          "## Main table: paper vs ours\n", md_table(main),
          "## GLUE average under each scoring convention\n",
          "The paper does not say which metric it used per task. The row with the smallest difference "
          "suggests the paper's convention.\n",
          md_table(conv.set_index(["size", "convention"]) if not conv.empty else conv, "{:.2f}"),
          "## Success checks from the proposal\n"]
    for k, v in chk.items():
        md.append(f"- {k}: {v}")
    md += ["", "## Where do we differ most?\n", analysis_notes(df, convention),
           "## Extension: encoder vs decoder on MNLI (matched accuracy)\n", md_table(dec, "{:.1f}")]
    (out_dir / "tables.md").write_text("\n".join(md))

    if not main.empty:
        (out_dir / "main_table.tex").write_text(latex_table(
            main, "GLUE validation scores of the Ettin encoders: paper versus our replication.", "tab:glue"))

    figs = {
        "ours_vs_paper": plot_ours_vs_paper(df, convention, out_dir / "ours_vs_paper.png"),
        "lr_sensitivity": plot_lr_sensitivity(df, convention, out_dir / "lr_sensitivity.png"),
        "mnli_enc_vs_dec": plot_mnli_enc_dec(df, out_dir / "mnli_enc_vs_dec.png"),
        "curves": plot_curves(hist, out_dir / "learning_curves.png"),
    }
    return {"main": main, "conventions": conv, "checks": chk, "decoder": dec, "figures": figs, "out_dir": out_dir}


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--convention", default="modernbert", choices=["modernbert", "accuracy", "f1"])
    a = ap.parse_args(argv)
    out = a.out or (a.results_dir / "report")
    res = make_report(a.results_dir, out, a.convention)
    print((out / "tables.md").read_text())
    print(f"\nFiles written to {out}:")
    for p in sorted(out.iterdir()):
        print("  ", p.name)


if __name__ == "__main__":
    main()
