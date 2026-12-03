"""Train and evaluate baseline models under both label definitions.

Input : data/processed/trials.parquet
Output: reports/metrics.csv          one row per (label, model, feature set)
        reports/metrics_by_phase.csv headline model broken out by phase
        reports/cross_label.csv      train on one label, score against the other
        reports/label_agreement.csv  status label vs TOP label on shared trials
        reports/importance_*.csv     what drives the headline models
        reports/predictions.parquet  test-set probabilities (for figures)

Split is by trial start date, never random: we want to know how a model
trained on past trials does on future ones, and a random split would let it
see the future of the same sponsors and drug programmes.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from features import add_derived, make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEED = 520

# Temporal split on start_date.
MIN_START = "2000-01-01"   # registry coverage is thin before this
VALID_FROM = "2011-01-01"  # three validation years: TOP has only ~80 labeled trials starting in 2013
TEST_FROM = "2014-01-01"
# Trials that started after this and are already closed are disproportionately
# the ones that failed fast (the successes are still running), so they are dropped.
MAX_START = "2019-12-31"


def assign_split(df):
    s = pd.Series("drop", index=df.index)
    d = df["start_date"]
    s[(d >= MIN_START) & (d < VALID_FROM)] = "train"
    s[(d >= VALID_FROM) & (d < TEST_FROM)] = "valid"
    s[(d >= TEST_FROM) & (d <= MAX_START)] = "test"
    return s


def metrics(y, p):
    y = np.asarray(y)
    return {
        "n": int(len(y)),
        "success_rate": float(y.mean()),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_success": average_precision_score(y, p),
        "pr_auc_failure": average_precision_score(1 - y, 1 - p),
        "brier": brier_score_loss(y, p),
        # Brier of always predicting the training base rate is the bar to beat.
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
    }


def bootstrap_auc(y, p, n=300):
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def fit_lr(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        m = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
        m.fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, m)
    return best[2], {"C": best[1]}


def fit_gbm(Xtr, ytr, Xva, yva, wide):
    m = lgb.LGBMClassifier(
        n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.3 if wide else 0.6,
        reg_lambda=5.0, random_state=SEED, n_jobs=8, verbose=-1,
    )
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
          callbacks=[lgb.early_stopping(150, verbose=False)])
    return m, {"trees": int(m.best_iteration_)}


def run(df, label, model, use_text, use_leaky=False):
    """Fit on train (tune on valid), return fitted pieces and test predictions."""
    d = df[df[label].notna() & (df["split"] != "drop")]
    tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])
    pre = make_preprocessor(scale=(model == "logreg"), use_text=use_text, use_leaky=use_leaky)
    Xtr = pre.fit_transform(tr).astype(np.float32)
    Xva, Xte = pre.transform(va).astype(np.float32), pre.transform(te).astype(np.float32)
    ytr, yva, yte = tr[label].astype(int), va[label].astype(int), te[label].astype(int)
    t0 = time.time()
    if model == "logreg":
        est, info = fit_lr(Xtr, ytr, Xva, yva)
    else:
        est, info = fit_gbm(Xtr, ytr, Xva, yva, wide=use_text)
    p = est.predict_proba(Xte)[:, 1]
    row = {"label": label, "model": model,
           "features": ("design+text" if use_text else "design") + ("+LEAKY" if use_leaky else ""),
           "n_train": len(tr), "n_valid": len(va), "n_features": Xtr.shape[1],
           **metrics(yte, p), **info, "fit_seconds": round(time.time() - t0, 1)}
    lo, hi = bootstrap_auc(yte, p)
    row["roc_auc_lo"], row["roc_auc_hi"] = lo, hi
    row["brier_base_rate"] = brier_score_loss(yte, np.full(len(yte), ytr.mean()))
    return {"row": row, "pre": pre, "est": est, "test": te, "p": p}


def gbm_importance(res, k=40):
    """Mean |SHAP| per feature on the test set (LightGBM's built-in TreeSHAP)."""
    X = res["pre"].transform(res["test"]).astype(np.float32)
    contrib = res["est"].predict(X, pred_contrib=True)
    contrib = contrib.toarray() if hasattr(contrib, "toarray") else np.asarray(contrib)
    contrib = contrib[:, :-1]  # last column is the bias term
    names = res["pre"].get_feature_names_out()
    Xd = X.toarray() if hasattr(X, "toarray") else X
    out = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(contrib).mean(0)})
    # Direction: does a higher feature value push towards success or failure?
    with np.errstate(invalid="ignore", divide="ignore"):
        Xf = np.nan_to_num(Xd)
        out["direction"] = [np.corrcoef(Xf[:, j], contrib[:, j])[0, 1] if Xf[:, j].std() > 0 else 0.0
                            for j in range(Xf.shape[1])]
    return out.sort_values("mean_abs_shap", ascending=False).head(k)


def main():
    REPORTS.mkdir(exist_ok=True)
    df = add_derived(pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet"))
    df["split"] = assign_split(df)
    print(pd.crosstab(df["split"], [df["label_status"].notna(), df["label_top"].notna()],
                      rownames=["split"], colnames=["has_status", "has_top"]))

    rows, results = [], {}
    configs = [(lab, model, text) for lab in ["label_status", "label_top"]
               for model, text in [("logreg", False), ("gbm", False), ("logreg", True), ("gbm", True)]]
    for lab, model, text in configs:
        res = run(df, lab, model, text)
        results[(lab, model, text)] = res
        rows.append(res["row"])
        r = res["row"]
        print(f"{lab:13s} {model:6s} {r['features']:12s} AUC {r['roc_auc']:.3f} "
              f"[{r['roc_auc_lo']:.3f}, {r['roc_auc_hi']:.3f}]  Brier {r['brier']:.4f} "
              f"(base {r['brier_base_rate']:.4f})  {r['fit_seconds']}s", flush=True)

    # Leakage ablation: what happens if we let the model see post-hoc fields?
    for lab in ["label_status", "label_top"]:
        res = run(df, lab, "gbm", False, use_leaky=True)
        rows.append(res["row"])
        print(f"{lab:13s} gbm    design+LEAKY AUC {res['row']['roc_auc']:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(REPORTS / "metrics.csv", index=False)

    # Headline = gradient boosting on design + text features.
    by_phase, preds, cross = [], [], []
    for lab in ["label_status", "label_top"]:
        res = results[(lab, "gbm", True)]
        te = res["test"].assign(p=res["p"], model_label=lab)
        preds.append(te[["nctid", "phases", "start_date", "label_status", "label_top", "p", "model_label"]])
        for ph in ["PHASE1", "PHASE2", "PHASE3"]:
            m = te["phases"].str.contains(ph)
            if m.sum() > 50 and te.loc[m, lab].nunique() == 2:
                by_phase.append({"label": lab, "phase": ph, **metrics(te.loc[m, lab].astype(int), te.loc[m, "p"])})
        gbm_importance(results[(lab, "gbm", False)]).to_csv(REPORTS / f"importance_{lab}.csv", index=False)

        # Cross-label: score this model on every test trial that has the *other* label.
        other = "label_top" if lab == "label_status" else "label_status"
        tt = df[(df["split"] == "test") & df[other].notna()]
        if len(tt) and tt[other].nunique() == 2:
            p = res["est"].predict_proba(res["pre"].transform(tt).astype(np.float32))[:, 1]
            cross.append({"trained_on": lab, "scored_against": other, **metrics(tt[other].astype(int), p)})
            both = tt[tt[lab].notna()]
            if len(both) and both[lab].nunique() == 2:
                pb = res["est"].predict_proba(res["pre"].transform(both).astype(np.float32))[:, 1]
                cross.append({"trained_on": lab, "scored_against": f"{lab} (same trials)",
                              **metrics(both[lab].astype(int), pb)})
    pd.DataFrame(by_phase).to_csv(REPORTS / "metrics_by_phase.csv", index=False)
    pd.DataFrame(cross).to_csv(REPORTS / "cross_label.csv", index=False)
    pd.concat(preds).to_parquet(REPORTS / "predictions.parquet", index=False)

    # How often do the two label definitions agree on the same trial?
    both = df[df["label_status"].notna() & df["label_top"].notna()]
    agree = pd.crosstab(both["overall_status"], both["label_top"].astype(int), margins=True)
    agree.to_csv(REPORTS / "label_agreement.csv")
    summary = {
        "n_trials_total": int(len(df)),
        "n_status_labeled_in_split": int((df["label_status"].notna() & (df["split"] != "drop")).sum()),
        "n_top_labeled_in_split": int((df["label_top"].notna() & (df["split"] != "drop")).sum()),
        "n_both_labels": int(len(both)),
        "label_agreement_rate": float((both["label_status"] == both["label_top"]).mean()),
        "completed_but_top_failure_rate": float(1 - both.loc[both["overall_status"] == "COMPLETED", "label_top"].mean()),
        "split_dates": {"min_start": MIN_START, "valid_from": VALID_FROM, "test_from": TEST_FROM, "max_start": MAX_START},
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n", agree, "\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
