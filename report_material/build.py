"""Build every table (LaTeX) and figure (PDF) of the report from the user's real result.json files.

Usage: python3 build.py   (paths are fixed below)
Writes: rep/tab/*.tex, rep/fig/*.pdf, rep/facts.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = "../ettin-glue-replication"   # path to the project folder
SP = "."   # folder that holds fin/results/results
sys.path.insert(0, PROJ)
from ettin_glue.config import PAPER_ENCODER_GLUE, PAPER_MNLI, PAPER_TASK_ORDER, SIZES  # noqa: E402
from ettin_glue.results import load_histories, load_runs, task_scores  # noqa: E402

RES = Path(SP) / "fin/results/results"
OUT = Path(SP) / "rep"
TAB, FIG = OUT / "tab", OUT / "fig"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NICE = {"cola": "CoLA", "sst2": "SST-2", "mrpc": "MRPC", "stsb": "STS-B", "qqp": "QQP", "mnli": "MNLI",
        "qnli": "QNLI", "rte": "RTE", "avg": "Avg"}
COLS = PAPER_TASK_ORDER
SIZE_COL = {"17m": "#257de0", "32m": "#f47230", "68m": "#00b894"}
EPOCH_CFG = {"mnli": 4, "sst2": 4, "rte": 4, "cola": 12, "mrpc": 12, "stsb": 12, "qnli": 5, "qqp": 3}
PAPER_EPOCH_MAX = {"mnli": 4, "sst2": 4, "rte": 4, "cola": 12, "mrpc": 12, "stsb": 12, "qnli": 12, "qqp": 12}

df = load_runs(RES)
hist = load_histories(RES)
facts = {}


def sgn(x, nd=1):
    """Signed number for LaTeX with a real minus sign."""
    if x is None or pd.isna(x):
        return "-"
    s = f"{abs(x):.{nd}f}"
    if round(x, nd) == 0:
        return f"{0:.{nd}f}"
    return ("$+$" if x > 0 else "$-$") + s


def lr_tex(lr):
    """1e-4 -> $1\\times10^{-4}$, 5e-5 -> $5\\times10^{-5}$"""
    e = int(np.floor(np.log10(lr) + 1e-9))
    m = lr / 10 ** e
    return f"${m:g}\\times10^{{{e}}}$"


def lr_lab(lr):
    e = int(np.floor(np.log10(lr) + 1e-9))
    return f"{lr / 10 ** e:g}e{e}"


def f1(x, nd=1):
    return "-" if x is None or pd.isna(x) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------------------
# core numbers
# --------------------------------------------------------------------------------------
def best_sweep(conv):
    d = df[(df.arch == "encoder") & (df.stage == "sweep")]
    idx = d.sort_values(["best_score", "lr"], ascending=[False, True]).groupby(["size", "task"]).head(1).index
    b = task_scores(d.loc[idx], conv)
    return b


def seeds(conv):
    d = df[(df.arch == "encoder") & (df.stage == "seeds")]
    return task_scores(d, conv)


def tables_for(conv):
    b = best_sweep(conv)
    s = seeds(conv)
    sweep = b.pivot(index="size", columns="task", values="score")[COLS]
    g = s.groupby(["size", "task"])["score"]
    mean = g.mean().unstack("task")[COLS]
    std = g.std(ddof=1).unstack("task")[COLS]
    n = g.count().unstack("task")[COLS]
    return b, sweep, mean, std, n


b_mod, sweep_mod, mean_mod, std_mod, n_mod = tables_for("modernbert")
paper = pd.DataFrame(PAPER_ENCODER_GLUE).T
paper_calc_avg = paper[COLS].mean(axis=1)
facts["paper_avg_stated"] = {s: PAPER_ENCODER_GLUE[s]["avg"] for s in SIZES}
facts["paper_avg_from_tasks"] = {s: round(float(paper_calc_avg[s]), 2) for s in SIZES}

avg_sweep = sweep_mod.mean(axis=1)
avg_mean = mean_mod.mean(axis=1)
facts["avg_sweep"] = {s: round(float(avg_sweep[s]), 2) for s in SIZES}
facts["avg_seedmean"] = {s: round(float(avg_mean[s]), 2) for s in SIZES}
facts["avg_gap_sweep"] = {s: round(float(avg_sweep[s] - paper.loc[s, "avg"]), 2) for s in SIZES}
facts["avg_gap_seedmean"] = {s: round(float(avg_mean[s] - paper.loc[s, "avg"]), 2) for s in SIZES}
facts["avg_gap_seedmean_vs_tasks"] = {s: round(float(avg_mean[s] - paper_calc_avg[s]), 2) for s in SIZES}
facts["sweep_best"] = {s: {t: round(float(sweep_mod.loc[s, t]), 2) for t in COLS} for s in SIZES}
facts["seed_mean"] = {s: {t: round(float(mean_mod.loc[s, t]), 2) for t in COLS} for s in SIZES}
facts["seed_std"] = {s: {t: (None if pd.isna(std_mod.loc[s, t]) else round(float(std_mod.loc[s, t]), 2)) for t in COLS} for s in SIZES}
facts["seed_n"] = {s: {t: int(n_mod.loc[s, t]) for t in COLS} for s in SIZES}
facts["task_gap_sweep"] = {s: {t: round(float(sweep_mod.loc[s, t] - paper.loc[s, t]), 2) for t in COLS} for s in SIZES}
facts["task_gap_seedmean"] = {s: {t: round(float(mean_mod.loc[s, t] - paper.loc[s, t]), 2) for t in COLS} for s in SIZES}

# ---------------- Table 1: main table ----------------
L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.4pt}",
     r"\begin{tabular}{@{}ll" + "r" * 9 + r"@{}}", r"\toprule",
     "Model & Row & " + " & ".join(NICE[c] for c in COLS) + r" & Avg \\", r"\midrule"]
for si, s in enumerate(SIZES):
    def row(label, vals, avg, first=False, italic=False):
        cells = [f1(v) for v in vals] + [f1(avg)]
        txt = f"{label} & " + " & ".join(cells) + r" \\"
        return ("Ettin-Enc-" + s if first else "") + " & " + txt
    L.append(row("Paper", [paper.loc[s, c] for c in COLS], paper.loc[s, "avg"], first=True))
    L.append(row("Ours, best of sweep", [sweep_mod.loc[s, c] for c in COLS], avg_sweep[s]))
    L.append(row(r"\quad difference", [sweep_mod.loc[s, c] - paper.loc[s, c] for c in COLS], None).replace(" & - \\\\", " & " + sgn(avg_sweep[s] - paper.loc[s, "avg"], 1) + r" \\"))
    # replace diff cells by signed formatting
    L[-1] = (" & " + r"\quad difference & " + " & ".join(sgn(sweep_mod.loc[s, c] - paper.loc[s, c]) for c in COLS)
             + " & " + sgn(avg_sweep[s] - paper.loc[s, "avg"]) + r" \\")
    L.append(row("Ours, seed mean", [mean_mod.loc[s, c] for c in COLS], avg_mean[s]))
    L.append(" & " + r"\quad difference & " + " & ".join(sgn(mean_mod.loc[s, c] - paper.loc[s, c]) for c in COLS)
             + " & " + sgn(avg_mean[s] - paper.loc[s, "avg"]) + r" \\")
    stds = []
    for c in COLS:
        if n_mod.loc[s, c] >= 2:
            stds.append(f"{std_mod.loc[s, c]:.1f}")
        else:
            stds.append(r"n/a$^{\dagger}$")
    L.append(" & " + r"\quad std over seeds & " + " & ".join(stds) + r" & \\")
    if si < len(SIZES) - 1:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{GLUE validation scores of the Ettin encoders, paper versus our replication. Scores are the "
      r"ModernBERT convention (every metric of a task averaged). ``Best of sweep'' is the best of our five learning-rate "
      r"runs per task. ``Seed mean'' reruns the chosen setting with three new seeds (one for MNLI and QQP$^{\dagger}$, so "
      r"no standard deviation). Differences are ours minus the paper. The paper's Avg is its printed average; the mean "
      r"of its eight task scores is within 0.1 of it.}",
      r"\label{tab:main}", r"\end{table}"]
(TAB / "main.tex").write_text("\n".join(L))

# ---------------- Table 2: conventions ----------------
conv_avgs = {}
for conv in ("modernbert", "accuracy", "f1"):
    _, sw, mn, sd, nn = tables_for(conv)
    conv_avgs[conv] = {"seed": mn.mean(axis=1), "sweep": sw.mean(axis=1), "tasks_seed": mn, "tasks_sweep": sw}
facts["conv_avg_seed"] = {c: {s: round(float(conv_avgs[c]["seed"][s]), 2) for s in SIZES} for c in conv_avgs}
facts["conv_avg_sweep"] = {c: {s: round(float(conv_avgs[c]["sweep"][s]), 2) for s in SIZES} for c in conv_avgs}
facts["conv_gap_seed"] = {c: {s: round(float(conv_avgs[c]["seed"][s] - paper.loc[s, "avg"]), 2) for s in SIZES} for c in conv_avgs}
facts["conv_gap_sweep"] = {c: {s: round(float(conv_avgs[c]["sweep"][s] - paper.loc[s, "avg"]), 2) for s in SIZES} for c in conv_avgs}
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{ModernBERT} & \multicolumn{2}{c}{Accuracy} & \multicolumn{2}{c}{F1} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"Model & Paper & Ours & Diff & Ours & Diff & Ours & Diff \\", r"\midrule"]
for s in SIZES:
    cells = [f"Ettin-Enc-{s}", f1(paper.loc[s, "avg"])]
    for conv in ("modernbert", "accuracy", "f1"):
        v = conv_avgs[conv]["seed"][s]
        cells += [f1(v), sgn(v - paper.loc[s, "avg"])]
    L.append(" & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{GLUE average (seed means) under three ways of turning a task's metrics into one number. "
      r"ModernBERT averages all metrics of a task. Accuracy uses accuracy for MRPC and QQP and matched accuracy for MNLI. "
      r"F1 uses F1 for MRPC and QQP.}", r"\label{tab:conv}", r"\end{table}"]
(TAB / "conventions.tex").write_text("\n".join(L))

# ---------------- Table 3: per-metric ----------------
s_all = seeds("modernbert")


def mmean(size, task, key):
    d = s_all[(s_all["size"] == size) & (s_all.task == task)]
    return float(d[key].mean())


metric_rows = [("MNLI", [("matched accuracy", "m_acc_m", "mnli"), ("mismatched accuracy", "m_acc_mm", "mnli")], "mnli"),
               ("QQP", [("accuracy", "m_acc", "qqp"), ("F1", "m_f1", "qqp")], "qqp"),
               ("MRPC", [("accuracy", "m_acc", "mrpc"), ("F1", "m_f1", "mrpc")], "mrpc"),
               ("STS-B", [("Pearson", "m_pearson", "stsb"), ("Spearman", "m_spearman", "stsb")], "stsb")]
facts["metric_breakdown"] = {}
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
     r"Task & Metric & 17m & 32m & 68m \\", r"\midrule"]
for gi, (name, ms, task) in enumerate(metric_rows):
    first = True
    for label, key, t in ms:
        vals = [mmean(s, t, key) for s in SIZES]
        facts["metric_breakdown"][f"{t}:{key}"] = {s: round(v, 2) for s, v in zip(SIZES, vals)}
        L.append((name if first else "") + f" & {label} & " + " & ".join(f1(v) for v in vals) + r" \\")
        first = False
    L.append(" & \\textit{paper, one number} & " + " & ".join(r"\textit{" + f1(paper.loc[s, task]) + "}" for s in SIZES) + r" \\")
    if gi < len(metric_rows) - 1:
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Every metric of the four tasks that report more than one (our seed means). "
      r"The italic row is the paper's single number for that task.}", r"\label{tab:metrics}", r"\end{table}"]
(TAB / "metrics.tex").write_text("\n".join(L))

# ---------------- Table 4: decoder extension ----------------
rows = []
facts["decoder"] = {}
for s in SIZES:
    e = df[(df.arch == "encoder") & (df.task == "mnli") & (df["size"] == s)]
    d = df[(df.arch == "decoder") & (df.task == "mnli") & (df["size"] == s)]
    e_seed = float(e[e.stage == "seeds"]["m_acc_m"].mean())
    d_seed = float(d[d.stage == "seeds"]["m_acc_m"].mean())
    e_sw = float(e[e.stage == "sweep"]["m_acc_m"].max())
    d_sw = float(d[d.stage == "sweep"]["m_acc_m"].max())
    # sweep run with the best selection score
    e_bs = e[e.stage == "sweep"].sort_values(["best_score", "lr"], ascending=[False, True]).iloc[0]
    d_bs = d[d.stage == "sweep"].sort_values(["best_score", "lr"], ascending=[False, True]).iloc[0]
    facts["decoder"][s] = {
        "enc_seed": e_seed, "dec_seed": d_seed, "gap_seed": e_seed - d_seed,
        "enc_sweep_bestscore_run": float(e_bs["m_acc_m"]), "dec_sweep_bestscore_run": float(d_bs["m_acc_m"]),
        "gap_sweep_bestscore_run": float(e_bs["m_acc_m"] - d_bs["m_acc_m"]),
        "enc_sweep_max": e_sw, "dec_sweep_max": d_sw,
        "paper_enc": PAPER_MNLI["encoder"][s], "paper_dec": PAPER_MNLI["decoder"][s],
        "paper_gap": PAPER_MNLI["encoder"][s] - PAPER_MNLI["decoder"][s],
        "dec_best_lr": float(d_bs["lr"]), "dec_best_epoch": int(d_bs["best_epoch"]),
        "dec_seed_mm": float(d[d.stage == "seeds"]["m_acc_mm"].mean()),
        "enc_seed_mm": float(e[e.stage == "seeds"]["m_acc_mm"].mean()),
    }
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Ours} & \multicolumn{3}{c}{Paper} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Size & Encoder & Decoder & Gap & Encoder & Decoder & Gap \\", r"\midrule"]
for s in SIZES:
    f = facts["decoder"][s]
    L.append(f"{s} & {f1(f['enc_seed'])} & {f1(f['dec_seed'])} & {f1(f['gap_seed'])} & {f1(f['paper_enc'])} & "
             f"{f1(f['paper_dec'])} & {f1(f['paper_gap'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{MNLI matched accuracy of each encoder and its paired decoder. Gap is encoder minus decoder. "
      r"Our numbers come from one fresh seed at the best learning rate of the sweep.}", r"\label{tab:dec}", r"\end{table}"]
(TAB / "decoder.tex").write_text("\n".join(L))

# ---------------- Appendix A: best LR and epochs ----------------
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}lrcccc@{}}", r"\toprule",
     r"Task & Epochs run (paper max) & 17m & 32m & 68m \\", r"\midrule"]
facts["best_lr_epoch"] = {}
for t in COLS:
    cells = []
    for s in SIZES:
        r_ = b_mod[(b_mod["size"] == s) & (b_mod.task == t)].iloc[0]
        cells.append(f"{lr_tex(r_['lr'])} / {int(r_['best_epoch'])}")
        facts["best_lr_epoch"][f"{s}:{t}"] = (float(r_["lr"]), int(r_["best_epoch"]))
    L.append(f"{NICE[t]} & {EPOCH_CFG[t]} ({PAPER_EPOCH_MAX[t]}) & " + " & ".join(cells) + r" \\")
L = [x.replace(r"@{}lrcccc@{}", r"@{}lccc@{}") if "begin{tabular}" in x else x for x in L]
# fix header (4 data columns: epochs, 17m, 32m, 68m)
L[3] = r"\begin{tabular}{@{}lcccc@{}}"
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Learning rate and best epoch of the best sweep run, written as ``learning rate / epoch''. "
      r"The second column is the schedule length we used, with the largest value in the paper's grid in brackets.}",
      r"\label{tab:bestlr}", r"\end{table}"]
L[0] = r"\begin{table}[H]"
(TAB / "bestlr.tex").write_text("\n".join(L))

# ---------------- Appendix B: full sweep ----------------
sw = task_scores(df[(df.arch == "encoder") & (df.stage == "sweep")], "modernbert")
lrs = sorted(sw.lr.unique())
L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     "Task & Model & " + " & ".join(lr_tex(l) for l in lrs) + r" \\", r"\midrule"]
facts["sweep_scores"] = {}
for ti, t in enumerate(COLS):
    for si, s in enumerate(SIZES):
        g = sw[(sw.task == t) & (sw["size"] == s)].sort_values("lr")
        vals = list(g["score"])
        mx = max(vals)
        facts["sweep_scores"][f"{s}:{t}"] = {f"{l:g}": round(float(v), 2) for l, v in zip(g["lr"], vals)}
        cells = [(r"\textbf{" + f1(v) + "}") if v == mx else f1(v) for v in vals]
        L.append((NICE[t] if si == 0 else "") + f" & {s} & " + " & ".join(cells) + r" \\")
    if ti < len(COLS) - 1:
        L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Score of every sweep run (seed 42, best epoch, ModernBERT convention) at each learning rate. The best run is in bold.}",
      r"\label{tab:sweep}", r"\end{table}"]
L[0] = r"\begin{table}[H]"
(TAB / "sweep.tex").write_text("\n".join(L))

# ---------------- Appendix C: seeds ----------------
L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"Task & Model & Sweep (42) & 101 & 202 & 303 & Mean & Std \\", r"\midrule"]
facts["seed_detail"] = {}
s_mod = seeds("modernbert")
for ti, t in enumerate(COLS):
    for si, s in enumerate(SIZES):
        bs = b_mod[(b_mod["size"] == s) & (b_mod.task == t)].iloc[0]["score"]
        g = s_mod[(s_mod.task == t) & (s_mod["size"] == s)].sort_values("seed")
        sc = {int(r_["seed"]): r_["score"] for _, r_ in g.iterrows()}
        vals = [sc.get(k) for k in (101, 202, 303)]
        present = [v for v in vals if v is not None]
        mean = float(np.mean(present))
        sd = float(np.std(present, ddof=1)) if len(present) > 1 else None
        facts["seed_detail"][f"{s}:{t}"] = {"sweep42": float(bs), "seeds": [None if v is None else float(v) for v in vals],
                                            "mean": mean, "std": sd}
        L.append((NICE[t] if si == 0 else "") + f" & {s} & {f1(bs)} & " + " & ".join("-" if v is None else f1(v) for v in vals)
                 + f" & {f1(mean)} & " + ("-" if sd is None else f"{sd:.1f}") + r" \\")
    if ti < len(COLS) - 1:
        L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Per-run scores at the chosen setting. The sweep column is the seed-42 run that picked the learning rate. "
      r"MNLI and QQP have one extra seed only. Mean and std use the extra seeds, not the sweep run.}",
      r"\label{tab:seeds}", r"\end{table}"]
L[0] = r"\begin{table}[H]"
(TAB / "seeds.tex").write_text("\n".join(L))

# ---------------- Appendix D: compute time ----------------
bench = json.load(open(RES / "benchmarks.json"))
facts["train_hours"] = {}
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
     r"Model & Runs & Train hours & Seconds per step \\", r"\midrule"]
tot = 0.0
for arch in ("encoder", "decoder"):
    for s in SIZES:
        d = df[(df.arch == arch) & (df["size"] == s)]
        h = d.train_minutes.sum() / 60
        tot += h
        facts["train_hours"][f"{arch}-{s}"] = round(float(h), 2)
        L.append(f"Ettin-{arch[:3].capitalize()}-{s} & {len(d)} & {h:.1f} & {bench[f'{arch}-{s}']['sec_per_step']:.3f} \\\\")
L += [r"\midrule", f"Total & {len(df)} & {tot:.1f} & \\\\", r"\bottomrule", r"\end{tabular}",
      r"\caption{Compute on one RTX 4050 Laptop GPU. Train hours add up the training time of all runs. The last column is "
      r"the measured time of one training step with batch size 32 and 256 tokens.}", r"\label{tab:compute}", r"\end{table}"]
L[0] = r"\begin{table}[H]"
(TAB / "compute.tex").write_text("\n".join(L))
facts["train_hours_total"] = round(float(tot), 2)
facts["n_runs"] = int(len(df))

# ---------------- Appendix E: 2-epoch test ----------------
ep = pd.read_csv(Path(SP) / "fin/reports/reports/epoch_test/all_runs.csv")
facts["epoch_test"] = {}
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
     r"Task & Schedule & $5\times10^{-5}$ & $8\times10^{-5}$ & $1\times10^{-4}$ \\", r"\midrule"]
for t, cfg_ep in (("qnli", 5), ("sst2", 4)):
    long = df[(df.arch == "encoder") & (df["size"] == "17m") & (df.task == t) & (df.stage == "sweep")]
    r_long, r_short = [], []
    for lr in (5e-5, 8e-5, 1e-4):
        r_long.append(float(long[np.isclose(long.lr, lr)].iloc[0]["m_acc"]))
        r_short.append(float(ep[(ep.task == t) & np.isclose(ep.lr, lr)].iloc[0]["m_acc"]))
    facts["epoch_test"][t] = {"long": r_long, "short": r_short, "delta": [a - b for a, b in zip(r_short, r_long)]}
    L.append(f"{NICE[t]} & {cfg_ep} epochs & " + " & ".join(f1(v, 2) for v in r_long) + r" \\")
    L.append(f" & 2 epochs & " + " & ".join(f1(v, 2) for v in r_short) + r" \\")
    L.append(f" & \\quad difference & " + " & ".join(sgn(a - b, 2) for a, b in zip(r_short, r_long)) + r" \\")
    if t == "qnli":
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Test of a shorter schedule on Ettin-Enc-17m (seed 42, accuracy). Same learning rate, but the schedule "
      r"(warm-up and decay) is stretched over 2 epochs instead of the longer one.}", r"\label{tab:ep2}", r"\end{table}"]
(TAB / "epoch2.tex").write_text("\n".join(L))

# best-epoch statistics for the big tasks
bb = b_mod.copy()
facts["best_epoch_big"] = {f"{r_['size']}:{r_['task']}": int(r_["best_epoch"]) for _, r_ in bb.iterrows()}

# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.labelcolor": "#222222", "text.color": "#222222", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 3, "figure.dpi": 150, "savefig.dpi": 300,
})

# Fig 1: gap to paper per task (seed mean), error bar = seed std
fig, ax = plt.subplots(figsize=(6.5, 2.9))
xs = np.arange(len(COLS) + 1)
w = 0.26
for k, s in enumerate(SIZES):
    gaps = [mean_mod.loc[s, c] - paper.loc[s, c] for c in COLS] + [avg_mean[s] - paper.loc[s, "avg"]]
    err = [0 if n_mod.loc[s, c] < 2 else std_mod.loc[s, c] for c in COLS] + [0]
    ax.bar(xs + (k - 1) * w, gaps, w * 0.92, color=SIZE_COL[s], label=f"Ettin-Enc-{s}", zorder=3)
    ax.errorbar(xs + (k - 1) * w, gaps, yerr=err, fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.6, zorder=4)
ax.axhline(0, color="#333333", lw=0.8, zorder=5)
ax.set_xticks(xs)
ax.set_xticklabels([NICE[c] for c in COLS] + ["Avg"])
ax.set_ylabel("ours minus paper (points)")
ax.set_ylim(-8, 3.0)
ax.legend(ncol=3, loc="upper right", frameon=False)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(FIG / "gap_to_paper.pdf")
plt.close(fig)

# Fig 2: LR sensitivity as drop from best LR
tasks = COLS
fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.6), sharex=True)
for ax, t in zip(axes.ravel(), tasks):
    for s in SIZES:
        g = sw[(sw.task == t) & (sw["size"] == s)].sort_values("lr")
        y = g["score"].values - g["score"].max()
        ax.plot(g["lr"], y, "-o", ms=3, lw=1.2, color=SIZE_COL[s], label=s)
    ax.set_xscale("log")
    ax.set_title(NICE[t])
    ax.set_xticks([1e-5, 1e-4])
    ax.set_xticklabels(["1e-5", "1e-4"])
    ax.minorticks_off()
for ax in axes[:, 0]:
    ax.set_ylabel("score minus best")
for ax in axes[1]:
    ax.set_xlabel("learning rate")
h, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / "lr_sensitivity.pdf")
plt.close(fig)

# Fig 3: learning curves for the four big tasks
h = hist[(hist.arch == "encoder") & (hist.stage == "sweep")]
big = ["mnli", "sst2", "qnli", "qqp"]
lr_list = sorted(h.lr.unique())
ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]
fig, axes = plt.subplots(4, 3, figsize=(6.5, 6.2))
for i, t in enumerate(big):
    for j, s in enumerate(SIZES):
        ax = axes[i, j]
        for lr, c in zip(lr_list, ramp):
            g = h[(h.task == t) & (h["size"] == s) & np.isclose(h.lr, lr)].sort_values("epoch")
            ax.plot(g["epoch"], g["score"], "-o", ms=2.6, lw=1.1, color=c, label=lr_lab(lr))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if j == 0:
            ax.set_ylabel(NICE[t] + " score")
        if i == 0:
            ax.set_title(f"Ettin-Enc-{s}")
        if i == len(big) - 1:
            ax.set_xlabel("epoch")
hh, ll = axes[0, 0].get_legend_handles_labels()
fig.legend(hh, ll, loc="lower center", ncol=5, frameon=False, title="learning rate", title_fontsize=7.5,
           bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / "learning_curves.pdf")
plt.close(fig)

# Fig 4: CoLA per epoch
hc = h[h.task == "cola"]
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=False)
for ax, s in zip(axes, SIZES):
    for lr, c in zip(lr_list, ramp):
        g = hc[(hc["size"] == s) & np.isclose(hc.lr, lr)].sort_values("epoch")
        ax.plot(g["epoch"], g["score"], "-", lw=1.1, color=c, label=lr_lab(lr))
    ax.axhline(paper.loc[s, "cola"], color="#d62728", ls="--", lw=1.1)
    ax.set_ylim(top=paper.loc[s, "cola"] + 6)
    ax.text(0.03, paper.loc[s, "cola"], "paper", color="#d62728", ha="left", va="bottom", fontsize=7,
            transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_title(f"Ettin-Enc-{s}")
    ax.set_xlabel("epoch")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
axes[0].set_ylabel("CoLA MCC")
hh, ll = axes[0].get_legend_handles_labels()
fig.legend(hh, ll, loc="lower center", ncol=5, frameon=False, title="learning rate", title_fontsize=7.5,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(FIG / "cola_epochs.pdf")
plt.close(fig)
cola_h = hc.groupby(["size"])["score"].agg(["max"])
facts["cola_best_epoch_score"] = {s: round(float(hc[hc["size"] == s]["score"].max()), 2) for s in SIZES}
facts["cola_median_last_epochs"] = {s: round(float(hc[(hc["size"] == s) & (hc.epoch >= 6)]["score"].median()), 2) for s in SIZES}

# Fig 5: encoder vs decoder on MNLI
fig, ax = plt.subplots(figsize=(3.6, 2.7))
xs = np.arange(len(SIZES))
for arch, col, off, mk in (("enc", "#257de0", -0.12, "o"), ("dec", "#6a4ce2", 0.12, "s")):
    ours = [facts["decoder"][s][f"{arch}_seed"] for s in SIZES]
    pap = [facts["decoder"][s][f"paper_{arch}"] for s in SIZES]
    for x, a, b in zip(xs, ours, pap):
        ax.plot([x + off, x + off], [a, b], color=col, lw=1.0, alpha=0.6, zorder=2)
    ax.scatter(xs + off, pap, marker=mk, facecolor="white", edgecolor=col, s=34, lw=1.3, zorder=3,
               label=("encoder" if arch == "enc" else "decoder") + ", paper")
    ax.scatter(xs + off, ours, marker=mk, color=col, s=30, zorder=4,
               label=("encoder" if arch == "enc" else "decoder") + ", ours")
ax.set_xticks(xs)
ax.set_xticklabels(SIZES)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("MNLI matched accuracy")
ax.legend(frameon=False, loc="upper left", fontsize=7)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(FIG / "mnli_enc_dec.pdf")
plt.close(fig)

# --------------------------------------------------------------------------------------
# extra facts used in the text
# --------------------------------------------------------------------------------------
# Sweep seed-42 vs seeds at identical settings
facts["sst2_seed42_gap"] = {s: round(float(facts["seed_detail"][f"{s}:sst2"]["mean"] - facts["seed_detail"][f"{s}:sst2"]["sweep42"]), 2)
                            for s in SIZES}
# average excluding CoLA (sweep best)
facts["avg_gap_sweep_no_cola"] = {s: round(float(sweep_mod.loc[s, [c for c in COLS if c != "cola"]].mean()
                                                 - paper.loc[s, [c for c in COLS if c != "cola"]].mean()), 2) for s in SIZES}
facts["avg_gap_seedmean_no_cola"] = {s: round(float(mean_mod.loc[s, [c for c in COLS if c != "cola"]].mean()
                                                   - paper.loc[s, [c for c in COLS if c != "cola"]].mean()), 2) for s in SIZES}
facts["cola_cost_in_avg_seedmean"] = {s: round(float((mean_mod.loc[s, "cola"] - paper.loc[s, "cola"]) / 8), 2) for s in SIZES}
facts["cola_cost_in_avg_sweep"] = {s: round(float((sweep_mod.loc[s, "cola"] - paper.loc[s, "cola"]) / 8), 2) for s in SIZES}
facts["qqp_cost_in_avg_seedmean"] = {s: round(float((mean_mod.loc[s, "qqp"] - paper.loc[s, "qqp"]) / 8), 2) for s in SIZES}
# larger tasks
facts["big_task_gap_seedmean"] = {s: {t: round(float(mean_mod.loc[s, t] - paper.loc[s, t]), 2) for t in ("sst2", "mnli", "qnli", "qqp")} for s in SIZES}
facts["checks"] = {
    "avg_within_1_seedmean": {s: bool(abs(avg_mean[s] - paper.loc[s, "avg"]) <= 1.0) for s in SIZES},
    "avg_within_1_sweep": {s: bool(abs(avg_sweep[s] - paper.loc[s, "avg"]) <= 1.0) for s in SIZES},
    "ordering_seedmean": bool(avg_mean["17m"] < avg_mean["32m"] < avg_mean["68m"]),
    "ordering_sweep": bool(avg_sweep["17m"] < avg_sweep["32m"] < avg_sweep["68m"]),
}

# ---- LR facts ----
lrs_sorted = sorted(sw.lr.unique())
worst_low, best_edge_top, best_edge_low, cnt = [], [], [], 0
for t in COLS:
    for s_ in SIZES:
        g = sw[(sw.task == t) & (sw["size"] == s_)].sort_values("lr")
        cnt += 1
        if g["score"].idxmin() == g.index[0]:
            worst_low.append(f"{s_}:{t}")
        if g["score"].idxmax() == g.index[-1]:
            best_edge_top.append(f"{s_}:{t}")
        if g["score"].idxmax() == g.index[0]:
            best_edge_low.append(f"{s_}:{t}")
facts["lr_lowest_is_worst"] = {"n": len(worst_low), "of": cnt, "which_not": [f"{s_}:{t}" for t in COLS for s_ in SIZES if f"{s_}:{t}" not in worst_low]}
facts["lr_best_at_top_edge"] = best_edge_top
facts["lr_best_at_bottom_edge"] = best_edge_low
# spread between best and worst LR per task/size
spread = {}
for t in COLS:
    for s_ in SIZES:
        g = sw[(sw.task == t) & (sw["size"] == s_)]
        spread[f"{s_}:{t}"] = round(float(g["score"].max() - g["score"].min()), 2)
facts["lr_spread"] = spread
g35 = {}
for t in COLS:
    for s_ in SIZES:
        g = sw[(sw.task == t) & (sw["size"] == s_)].sort_values("lr")
        g35[f"{s_}:{t}"] = round(float(g["score"].max() - g[g.lr >= 3e-5]["score"].min()), 2)
facts["lr_spread_3e5_and_up"] = g35
# expected maximum of n standard normals (Monte Carlo)
rng = np.random.default_rng(0)
z = rng.standard_normal((200000, 160))
facts["exp_max_normal"] = {"5": round(float(z[:, :5].max(axis=1).mean()), 3), "160": round(float(z.max(axis=1).mean()), 3)}
# decoder vs encoder step time
facts["step_ratio_dec_enc"] = {s_: round(bench[f"decoder-{s_}"]["sec_per_step"] / bench[f"encoder-{s_}"]["sec_per_step"], 3) for s_ in SIZES}
# decoder gaps to paper
facts["decoder_gap_to_paper"] = {s_: {"enc": round(facts["decoder"][s_]["enc_seed"] - facts["decoder"][s_]["paper_enc"], 2),
                                      "dec": round(facts["decoder"][s_]["dec_seed"] - facts["decoder"][s_]["paper_dec"], 2)} for s_ in SIZES}
# dev-set noise
facts["sweep_minus_seedmean_by_task"] = {s_: {t: round(float(sweep_mod.loc[s_, t] - mean_mod.loc[s_, t]), 2) for t in COLS} for s_ in SIZES}
facts["mean_abs_sweep_minus_seedmean"] = round(float(np.mean([abs(sweep_mod.loc[s_, t] - mean_mod.loc[s_, t]) for s_ in SIZES for t in COLS if t not in ("mnli", "qqp")])), 2)
# max std of seeds
facts["max_seed_std"] = {"value": round(float(np.nanmax(std_mod.values)), 2)}
# MNLI best epoch etc and QQP last epoch
facts["qqp_best_epochs_all_sweep_runs"] = sorted(set(int(x) for x in df[(df.task == "qqp") & (df.stage == "sweep") & (df.arch == "encoder")].best_epoch))
facts["qnli_best_epochs_all_sweep_runs"] = sorted(set(int(x) for x in df[(df.task == "qnli") & (df.stage == "sweep") & (df.arch == "encoder")].best_epoch))
# QQP last-epoch vs previous epoch gain at best LR (is it still rising?)
hq = hist[(hist.arch == "encoder") & (hist.stage == "sweep") & (hist.task == "qqp")]
rise = {}
for s_ in SIZES:
    lr_ = b_mod[(b_mod["size"] == s_) & (b_mod.task == "qqp")].iloc[0]["lr"]
    g = hq[(hq["size"] == s_) & np.isclose(hq.lr, lr_)].sort_values("epoch")
    rise[s_] = round(float(g["score"].iloc[-1] - g["score"].iloc[-2]), 2)
facts["qqp_last_epoch_gain"] = rise

facts["tasks_with_sweep_diverged"] = int(df.diverged.sum())
json.dump(facts, open(OUT / "facts.json", "w"), indent=1, default=float)
print("done", len(facts), "fact groups;", len(list(TAB.glob('*.tex'))), "tables;", len(list(FIG.glob('*.pdf'))), "figures")
