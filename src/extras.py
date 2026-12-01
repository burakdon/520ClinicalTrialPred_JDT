"""Two follow-up experiments on top of train.py.

1. TOP's own split, one model per phase, the way the HINT paper evaluates.
   Our headline numbers use a split by start date, which is stricter and not
   comparable with published TOP results. This puts our model on their split.
2. Probability calibration. The models are fit on 2000-2010 trials, and the
   success rate drifts over time, so raw probabilities are off on 2014-2019.
   We refit a one-variable logistic (Platt scaling) on the 2011-2013
   validation predictions and apply it to the test years.

Input : data/processed/trials.parquet, data/top/phase_*.csv
Output: reports/top_split_by_phase.csv
        reports/calibration.csv
        reports/calibration_predictions.parquet   (for make_figures.py)
Run   : cd src && python extras.py               (~3 min)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score

from features import add_derived, make_preprocessor
from train import ROOT, REPORTS, assign_split, bootstrap_auc, fit_gbm, fit_lr, metrics

TOP = ROOT / "data" / "top"

# HINT's results in Fu et al., Patterns 3(4), 2022, Table 2 (mean of 30 runs), on the published
# TOP test sets (627 / 1,653 / 1,140 trials). Our extracted counts differ in II and III. The earlier arXiv v3 reports different, higher
# numbers on a smaller, earlier version of the data, so it is not comparable with these files.
HINT = {
    "I": {"roc_auc": 0.576, "pr_auc_success": 0.567, "f1": 0.665},
    "II": {"roc_auc": 0.645, "pr_auc_success": 0.629, "f1": 0.620},
    "III": {"roc_auc": 0.723, "pr_auc_success": 0.811, "f1": 0.847},
}


def fit_predict(tr, va, te, label, model, use_text):
    pre = make_preprocessor(scale=(model == "logreg"), use_text=use_text)
    Xtr = pre.fit_transform(tr).astype(np.float32)
    Xva, Xte = pre.transform(va).astype(np.float32), pre.transform(te).astype(np.float32)
    ytr, yva = tr[label].astype(int), va[label].astype(int)
    if model == "logreg":
        est, _ = fit_lr(Xtr, ytr, Xva, yva)
    else:
        est, _ = fit_gbm(Xtr, ytr, Xva, yva, wide=use_text)
    return est.predict_proba(Xva)[:, 1], est.predict_proba(Xte)[:, 1]


# --------------------------------------------------------------------------- 1
def top_split(df):
    """Train / tune / test on TOP's own files, one model per phase, like HINT.

    A Phase 1/2 trial sits in both the Phase I and Phase II files, so it is
    used in both per-phase models, exactly as in the benchmark.
    """
    feats = df.drop(columns=["label_top", "top_phase", "top_split"], errors="ignore")
    rows = []
    for phase in ["I", "II", "III"]:
        parts = {}
        for split in ["train", "valid", "test"]:
            t = pd.read_csv(TOP / f"phase_{phase}_{split}.csv", usecols=["nctid", "label"])
            t = t.drop_duplicates("nctid").rename(columns={"label": "label_top"})
            parts[split] = t.merge(feats, on="nctid", how="inner")
        tr, va, te = parts["train"], parts["valid"], parts["test"]
        for model, text in [("logreg", False), ("gbm", False), ("gbm", True)]:
            _, p = fit_predict(tr, va, te, "label_top", model, text)
            y = te["label_top"].astype(int)
            lo, hi = bootstrap_auc(y, p)
            rows.append({
                "phase": phase, "model": model, "features": "design+text" if text else "design",
                "n_train": len(tr), "n_valid": len(va), **metrics(y, p),
                "roc_auc_lo": lo, "roc_auc_hi": hi,
                "f1": f1_score(y, (p >= 0.5).astype(int)),
                "hint_roc_auc": HINT[phase]["roc_auc"], "hint_pr_auc": HINT[phase]["pr_auc_success"],
                "hint_f1": HINT[phase]["f1"],
            })
            r = rows[-1]
            print(f"TOP split phase {phase:3s} {model:6s} {r['features']:11s} AUC {r['roc_auc']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  (HINT {r['hint_roc_auc']:.3f})  n_test={r['n']}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "top_split_by_phase.csv", index=False)
    return out


# --------------------------------------------------------------------------- 2
def calibration(df):
    """Platt scaling fit on the validation years, applied to the test years."""
    rows, preds = [], []
    for label in ["label_status", "label_top"]:
        d = df[df[label].notna() & (df["split"] != "drop")]
        tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])
        p_va, p_te = fit_predict(tr, va, te, label, "gbm", True)
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        platt = LogisticRegression(C=1e6).fit(logit(p_va).reshape(-1, 1), va[label].astype(int))
        p_cal = platt.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]
        y = te[label].astype(int)
        for name, p in [("raw", p_te), ("platt_on_valid", p_cal)]:
            rows.append({"label": label, "probabilities": name, **metrics(y, p),
                         "mean_predicted": float(p.mean()),
                         "brier_base_rate_train": brier_score_loss(y, np.full(len(y), tr[label].mean())),
                         "brier_base_rate_valid": brier_score_loss(y, np.full(len(y), va[label].mean()))})
            r = rows[-1]
            print(f"calibration {label:13s} {name:15s} Brier {r['brier']:.4f}  log loss {r['log_loss']:.4f}  "
                  f"mean p {r['mean_predicted']:.3f} vs actual {r['success_rate']:.3f}", flush=True)
        preds.append(pd.DataFrame({"label": label, "y": y.values, "p_raw": p_te, "p_cal": p_cal}))
    pd.DataFrame(rows).to_csv(REPORTS / "calibration.csv", index=False)
    pd.concat(preds).to_parquet(REPORTS / "calibration_predictions.parquet", index=False)


def main():
    df = add_derived(pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet"))
    df["split"] = assign_split(df)
    top_split(df)
    calibration(df)


if __name__ == "__main__":
    main()
