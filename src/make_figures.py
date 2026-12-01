"""Slide-ready figures from the files train.py wrote. Output: reports/figures/*.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b9b8b2"
COLOR = {"label_status": BLUE, "label_top": ORANGE}       # colour follows the label definition everywhere
NAME = {"label_status": "Status label (completed vs stopped)", "label_top": "TOP label (trial met its goal)"}
SHORT = {"label_status": "Status label", "label_top": "TOP label"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def fig_models():
    m = pd.read_csv(REP / "metrics.csv")
    m["config"] = m["model"].map({"logreg": "Logistic regression", "gbm": "Gradient boosting"}) + " · " + \
        m["features"].str.replace("+LEAKY", " + post-hoc fields", regex=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, lab in zip(axes, ["label_status", "label_top"]):
        d = m[m["label"] == lab].iloc[::-1]
        leaky = d["features"].str.contains("LEAKY")
        ax.barh(d["config"], d["roc_auc"] - 0.5, left=0.5, height=0.62,
                color=[GRAY if l else COLOR[lab] for l in leaky])
        ax.errorbar(d["roc_auc"], d["config"], xerr=[d["roc_auc"] - d["roc_auc_lo"], d["roc_auc_hi"] - d["roc_auc"]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        for y, (v, hi) in enumerate(zip(d["roc_auc"], d["roc_auc_hi"])):
            ax.text(hi + 0.008, y, f"{v:.3f}", va="center", color=INK, fontsize=10)
        ax.set_title(NAME[lab])
        ax.set_xlabel("Test ROC-AUC (0.5 = chance), 95% interval")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
    axes[0].set_xlim(0.5, max(0.9, m["roc_auc_hi"].max() + 0.06))
    fig.supxlabel("Grey bars add fields only known after the trial ran: a leakage check, not a usable model",
                  x=0.01, ha="left", fontsize=10, color=INK2)
    save(fig, "model_comparison.png")


def fig_agreement():
    a = pd.read_csv(REP / "label_agreement.csv", index_col=0)
    a = a.drop(index="All", errors="ignore")
    a.columns = [str(c) for c in a.columns]
    a = a[a["All"] >= 30].sort_values("All", ascending=True)
    share_ok = a["1"] / a["All"]
    fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.6 * len(a)))
    names = [f"{s.title()}  (n={n:,})" for s, n in zip(a.index, a["All"])]
    ax.barh(names, share_ok, height=0.6, color=ORANGE, label="TOP: success")
    ax.barh(names, 1 - share_ok, left=share_ok, height=0.6, color=GRAY, label="TOP: failure",
            edgecolor=SURFACE, linewidth=2)
    for y, v in enumerate(share_ok):
        if v > 0.08:
            ax.text(v / 2, y, f"{v:.0%}", ha="center", va="center", color="white", fontweight="bold")
        if 1 - v > 0.08:
            ax.text(v + (1 - v) / 2, y, f"{1 - v:.0%}", ha="center", va="center", color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_xlabel("Share of trials with that registry status")
    ax.set_title("Finishing a trial is not the same as succeeding")
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    save(fig, "label_agreement.png")


def fig_calibration():
    p = pd.read_parquet(REP / "predictions.parquet")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.04, 0.09, "perfect calibration", color=INK2, fontsize=9, rotation=42)
    for lab in ["label_status", "label_top"]:
        d = p[p["model_label"] == lab]
        bins = pd.qcut(d["p"], 10, duplicates="drop")
        g = d.groupby(bins, observed=True).agg(pred=("p", "mean"), obs=(lab, "mean"))
        ax.plot(g["pred"], g["obs"], color=COLOR[lab], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=SHORT[lab])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability of success (decile mean)")
    ax.set_ylabel("Observed success rate")
    ax.set_title("Are the probabilities trustworthy?")
    ax.legend(loc="upper left")
    save(fig, "calibration.png")


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, lab in zip(axes, ["label_status", "label_top"]):
        d = pd.read_csv(REP / f"importance_{lab}.csv").head(15).iloc[::-1]
        names = d["feature"].str.replace(r"^(num|cat)__", "", regex=True).str.replace("__", ": ")
        arrows = np.where(d["direction"] > 0.1, "  ↑ success", np.where(d["direction"] < -0.1, "  ↓ success", ""))
        ax.barh(names, d["mean_abs_shap"], height=0.62, color=COLOR[lab])
        for y, (v, a) in enumerate(zip(d["mean_abs_shap"], arrows)):
            ax.text(v, y, a, va="center", color=INK2, fontsize=9)
        ax.set_xlim(0, d["mean_abs_shap"].max() * 1.3)
        ax.set_title(SHORT[lab])
        ax.set_xlabel("Mean |SHAP| on test trials (log-odds)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
    fig.suptitle("What drives the prediction (gradient boosting, design features)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "feature_importance.png")


def fig_phase():
    d = pd.read_csv(REP / "metrics_by_phase.csv")
    phases = ["PHASE1", "PHASE2", "PHASE3"]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.36
    for i, lab in enumerate(["label_status", "label_top"]):
        v = d[d["label"] == lab].set_index("phase")["roc_auc"].reindex(phases)
        x = np.arange(len(phases)) + (i - 0.5) * (w + 0.03)
        ax.bar(x, v - 0.5, bottom=0.5, width=w, color=COLOR[lab], label=SHORT[lab])
        for xi, vi in zip(x, v):
            if pd.notna(vi):
                ax.text(xi, vi + 0.005, f"{vi:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(np.arange(len(phases)), ["Phase 1", "Phase 2", "Phase 3"])
    ax.set_ylim(0.5, max(0.85, d["roc_auc"].max() + 0.05))
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Performance by phase (gradient boosting, design + text)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "auc_by_phase.png")


def fig_top_split():
    """Our model on TOP's own split vs the published HINT numbers (needs extras.py)."""
    f = REP / "top_split_by_phase.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[(d["model"] == "gbm") & (d["features"] == "design+text")].set_index("phase").reindex(["I", "II", "III"])
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - (w + 0.03) / 2, d["hint_roc_auc"] - 0.5, bottom=0.5, width=w, color=GRAY, label="HINT (published)")
    ax.bar(x + (w + 0.03) / 2, d["roc_auc"] - 0.5, bottom=0.5, width=w, color=ORANGE, label="Ours (GBM, design + text)")
    ax.errorbar(x + (w + 0.03) / 2, d["roc_auc"], yerr=[d["roc_auc"] - d["roc_auc_lo"], d["roc_auc_hi"] - d["roc_auc"]],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for xi, h, o, hi in zip(x, d["hint_roc_auc"], d["roc_auc"], d["roc_auc_hi"]):
        ax.text(xi - (w + 0.03) / 2, h + 0.005, f"{h:.2f}", ha="center", color=INK, fontsize=10)
        ax.text(xi + (w + 0.03) / 2, hi + 0.005, f"{o:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x, ["Phase I", "Phase II", "Phase III"])
    ax.set_ylim(0.5, max(0.85, d["roc_auc_hi"].max() + 0.05))
    ax.set_ylabel("Test ROC-AUC on TOP's split")
    ax.set_title("TOP split files and published HINT values")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "top_split_vs_hint.png")


def fig_recalibrated():
    """Reliability curves before and after Platt scaling on the validation years (needs extras.py)."""
    f = REP / "calibration_predictions.parquet"
    if not f.exists():
        return
    p = pd.read_parquet(f)
    c = pd.read_csv(REP / "calibration.csv").set_index(["label", "probabilities"])["brier"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    for ax, lab in zip(axes, ["label_status", "label_top"]):
        d = p[p["label"] == lab]
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        for col, colr, name in [("p_raw", GRAY, "raw"), ("p_cal", COLOR[lab], "recalibrated")]:
            bins = pd.qcut(d[col], 10, duplicates="drop")
            g = d.groupby(bins, observed=True).agg(pred=(col, "mean"), obs=("y", "mean"))
            key = "raw" if col == "p_raw" else "platt_on_valid"
            ax.plot(g["pred"], g["obs"], color=colr, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{name} (Brier {c[(lab, key)]:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("Predicted probability of success (decile mean)")
        ax.set_title(SHORT[lab])
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Observed success rate")
    fig.suptitle("Recalibrating on the 2011-2013 validation years", x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "recalibration.png")


if __name__ == "__main__":
    fig_models(); fig_agreement(); fig_calibration(); fig_importance(); fig_phase()
    fig_top_split(); fig_recalibrated()
