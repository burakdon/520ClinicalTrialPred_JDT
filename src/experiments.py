"""Follow-up experiments on top of train.py. Nothing here overwrites the saved
baseline results in reports/: everything goes to reports/experiments/.

1. Feature ablation : sponsor track record, drug history, TOP drug structures
2. Tuning           : LightGBM and logistic regression searched on the validation years
3. Training window  : does starting the training data in 2005 or 2007 change anything?

Rule kept throughout: every choice (features, hyperparameters, window) is made on
the 2011-2013 validation years. Test-year numbers are reported for each option so
the table is complete, but they are not used to pick anything.

Run: cd src && python experiments.py        (~20 min; add step names to run only some, e.g. `tuning`)
"""
import ast
import glob
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from features import add_derived, make_preprocessor
from history import DRUG, SPONSOR, add_history
from train import MAX_START, MIN_START, ROOT, SEED, TEST_FROM, VALID_FROM, bootstrap_auc, metrics

OUT = ROOT / "reports" / "experiments"
LABELS = ["label_status", "label_top"]
# train.py's LightGBM settings, so "baseline" rows reproduce reports/metrics.csv
BASE = dict(learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8,
            colsample_bytree=0.6, reg_lambda=5.0, reg_alpha=0.0)
N_TUNING_TRIALS = 40


def assign_split(df, min_start=MIN_START):
    s = pd.Series("drop", index=df.index)
    d = df["start_date"]
    s[(d >= min_start) & (d < VALID_FROM)] = "train"
    s[(d >= VALID_FROM) & (d < TEST_FROM)] = "valid"
    s[(d >= TEST_FROM) & (d <= MAX_START)] = "test"
    return s


def load():
    df = add_derived(pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet")).reset_index(drop=True)
    df["split"] = assign_split(df)
    train = df[df["split"] == "train"]
    # shrinkage targets come from the training years only
    df = add_history(df, base_status=train["label_status"].mean(), base_top=train["label_top"].mean())
    # drug structures (SMILES strings) ship with the TOP files, so only TOP trials have them
    smi = pd.concat(pd.read_csv(f, usecols=["nctid", "smiless"]) for f in sorted(glob.glob(str(ROOT / "data/top/phase_*.csv"))))
    smi = smi.drop_duplicates("nctid").set_index("nctid")["smiless"].map(lambda s: " ".join(ast.literal_eval(s)))
    df["smiles"] = df["nctid"].map(smi).fillna("")
    return df


def matrices(df, label, extra=(), use_text=False, scale=False, smiles=False, min_start=MIN_START):
    split = assign_split(df, min_start)
    d = df[df[label].notna() & (split != "drop")]
    parts = [d[split.loc[d.index] == s] for s in ["train", "valid", "test"]]
    pre = make_preprocessor(scale=scale, use_text=use_text, extra_numeric=extra)
    X = [pre.fit_transform(parts[0])] + [pre.transform(p) for p in parts[1:]]
    if smiles:  # character n-grams of the SMILES string: a crude structural fingerprint, no chemistry library needed
        tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5, max_features=20000,
                             sublinear_tf=True, lowercase=False)
        S = [tf.fit_transform(parts[0]["smiles"])] + [tf.transform(p["smiles"]) for p in parts[1:]]
        X = [hstack([x, s]).tocsr() for x, s in zip(X, S)]
    X = [x.astype(np.float32) for x in X]
    y = [p[label].astype(int).values for p in parts]
    return X, y, parts


def fit_gbm(X, y, params, n_trees=None):
    """Early stopping on the validation years, or a fixed number of trees if n_trees is given."""
    m = lgb.LGBMClassifier(n_estimators=n_trees or 3000, subsample_freq=1, random_state=SEED, n_jobs=8,
                           verbose=-1, **params)
    if n_trees:
        m.fit(vstack([X[0], X[1]]), np.r_[y[0], y[1]])  # final refit on train + validation years
    else:
        m.fit(X[0], y[0], eval_set=[(X[1], y[1])], eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False)])
    return m


def fit_lr(X, y, grid=((0.01, "l2"), (0.03, "l2"), (0.1, "l2"), (0.3, "l2"), (1.0, "l2"))):
    best = None
    for C, pen in grid:
        m = LogisticRegression(C=C, penalty=pen, max_iter=2000, solver="liblinear").fit(X[0], y[0])
        auc = roc_auc_score(y[1], m.predict_proba(X[1])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, m, {"C": C, "penalty": pen})
    return best[1], best[2]


def score(name, label, est, X, y, **info):
    p_va, p_te = est.predict_proba(X[1])[:, 1], est.predict_proba(X[2])[:, 1]
    lo, hi = bootstrap_auc(y[2], p_te)
    row = {"label": label, "experiment": name, "n_train": len(y[0]), "n_features": X[0].shape[1],
           "valid_auc": roc_auc_score(y[1], p_va), "test_auc": roc_auc_score(y[2], p_te),
           "test_auc_lo": lo, "test_auc_hi": hi, "test_brier": metrics(y[2], p_te)["brier"], **info}
    print(f"{label:13s} {name:44s} valid {row['valid_auc']:.4f}  test {row['test_auc']:.4f} "
          f"[{lo:.3f}, {hi:.3f}]", flush=True)
    return row, p_te


# --------------------------------------------------------------------------- 1
def ablation(df):
    rows = []
    sets = [("baseline", []), ("+ sponsor track record", SPONSOR), ("+ drug history", DRUG),
            ("+ sponsor and drug history", SPONSOR + DRUG)]
    for label in LABELS:
        for name, extra in sets:
            X, y, _ = matrices(df, label, extra)
            rows.append(score(f"gbm design {name}", label, fit_gbm(X, y, BASE), X, y)[0])
        for name, extra in [sets[0], sets[3]]:
            X, y, _ = matrices(df, label, extra, scale=True)
            est, info = fit_lr(X, y)
            rows.append(score(f"logreg design {name}", label, est, X, y, **info)[0])
            X, y, _ = matrices(df, label, extra, use_text=True)
            rows.append(score(f"gbm design+text {name}", label, fit_gbm(X, y, {**BASE, "colsample_bytree": 0.3}), X, y)[0])
    for name, extra in [("baseline + drug structures", []), ("+ history + drug structures", SPONSOR + DRUG)]:
        X, y, _ = matrices(df, "label_top", extra, smiles=True)
        rows.append(score(f"gbm design {name}", "label_top", fit_gbm(X, y, {**BASE, "colsample_bytree": 0.3}), X, y)[0])
    pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False)


# --------------------------------------------------------------------------- 2
def tuning(df):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows, preds, best_params = [], [], {}
    for label in LABELS:
        X, y, parts = matrices(df, label, SPONSOR + DRUG)

        def objective(trial):
            params = dict(
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.15, 0.9),
                reg_lambda=trial.suggest_float("reg_lambda", 0.1, 50, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5, log=True),
            )
            m = fit_gbm(X, y, params)
            trial.set_user_attr("trees", int(m.best_iteration_))
            return roc_auc_score(y[1], m.predict_proba(X[1])[:, 1])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial({**BASE, "reg_alpha": 1e-3})  # the untuned settings are trial 0, so tuning can only match or beat them on validation
        t0 = time.time()
        study.optimize(objective, n_trials=N_TUNING_TRIALS)
        params, trees = study.best_params, study.best_trial.user_attrs["trees"]
        best_params[label] = {**params, "trees": trees, "valid_auc": study.best_value,
                              "search_seconds": round(time.time() - t0)}
        base = fit_gbm(X, y, BASE)
        row, p_base = score("gbm design+history, untuned", label, base, X, y, trees=int(base.best_iteration_))
        rows.append(row)
        tuned = fit_gbm(X, y, params)
        row, p_tuned = score("gbm design+history, tuned", label, tuned, X, y, trees=trees)
        rows.append(row)
        refit = fit_gbm(X, y, params, n_trees=int(trees * 1.15))
        p_refit = refit.predict_proba(X[2])[:, 1]
        lo, hi = bootstrap_auc(y[2], p_refit)
        rows.append({"label": label, "experiment": "gbm design+history, tuned, refit on train+valid",
                     "n_train": len(y[0]) + len(y[1]), "n_features": X[0].shape[1], "valid_auc": np.nan,
                     "test_auc": roc_auc_score(y[2], p_refit), "test_auc_lo": lo, "test_auc_hi": hi,
                     "test_brier": metrics(y[2], p_refit)["brier"], "trees": int(trees * 1.15)})
        print(f"{label:13s} {'tuned, refit on train+valid':44s} valid    n/a  test {rows[-1]['test_auc']:.4f} "
              f"[{lo:.3f}, {hi:.3f}]", flush=True)

        Xs, ys, _ = matrices(df, label, SPONSOR + DRUG, scale=True)
        grid = [(C, pen) for pen in ["l2", "l1"] for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]]
        est, info = fit_lr(Xs, ys, grid)
        rows.append(score("logreg design+history, tuned", label, est, Xs, ys, **info)[0])

        preds.append(pd.DataFrame({"nctid": parts[2]["nctid"].values, "label": label, "y": y[2],
                                   "p_untuned": p_base, "p_tuned": p_tuned, "p_tuned_refit": p_refit}))
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    pd.concat(preds).to_parquet(OUT / "predictions_history_models.parquet", index=False)
    (OUT / "best_params.json").write_text(json.dumps(best_params, indent=2))


# --------------------------------------------------------------------------- 3
def window(df):
    rows = []
    for label in LABELS:
        for min_start in ["2000-01-01", "2005-01-01", "2007-01-01"]:
            for name, extra in [("design", []), ("design+history", SPONSOR + DRUG)]:
                X, y, _ = matrices(df, label, extra, min_start=min_start)
                rows.append(score(f"gbm {name}, train from {min_start[:4]}", label, fit_gbm(X, y, BASE), X, y,
                                  train_from=int(min_start[:4]))[0])
    pd.DataFrame(rows).to_csv(OUT / "training_window.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    steps = {"ablation": ablation, "window": window, "tuning": tuning}
    for step in [steps[a] for a in sys.argv[1:]] or steps.values():  # e.g. `python experiments.py tuning`
        print(f"\n===== {step.__name__} =====", flush=True)
        step(data)
