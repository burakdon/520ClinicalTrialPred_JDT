"""Where do the headline models go wrong?

Uses the saved test-set predictions of the two headline models
(gradient boosting, design + text) from train.py.

Input : reports/predictions.parquet, data/processed/trials.parquet
Output: reports/experiments/errors_confident_<label>.csv   20 worst misses in each direction
        reports/experiments/error_segments.csv             performance inside each segment
        reports/experiments/error_by_stop_reason.csv       which kinds of failure the model sees coming
Run   : cd src && python error_analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train import ROOT

OUT = ROOT / "reports" / "experiments"
COLS = ["nctid", "brief_title", "phases", "lead_sponsor", "sponsor_class", "overall_status", "stop_reason",
        "why_stopped", "healthy_volunteers", "conditions", "condition_mesh", "intervention_types",
        "enrollment", "primary_purpose"]


def segments(d, label):
    """Named boolean masks over the test trials."""
    onc = d["condition_mesh"].fillna("").str.contains("Neoplasms")
    seg = {
        "all": np.ones(len(d), bool),
        "phase 1": d["phases"].str.contains("PHASE1") & ~d["phases"].str.contains("PHASE2"),
        "phase 2": d["phases"].str.contains("PHASE2") & ~d["phases"].str.contains("PHASE3"),
        "phase 3": d["phases"].str.contains("PHASE3"),
        "industry sponsor": d["sponsor_class"] == "INDUSTRY",
        "non-industry sponsor": d["sponsor_class"] != "INDUSTRY",
        "oncology": onc,
        "not oncology": ~onc,
        "healthy volunteers": d["healthy_volunteers"] == True,   # noqa: E712
        "patients": d["healthy_volunteers"] == False,            # noqa: E712
    }
    rows = []
    for name, m in seg.items():
        m = np.asarray(m, bool)
        y, p = d.loc[m, label].astype(int), d.loc[m, "p"]
        rows.append({
            "label": label, "segment": name, "n": int(m.sum()), "success_rate": y.mean(), "mean_predicted": p.mean(),
            "gap_predicted_minus_actual": p.mean() - y.mean(),
            "roc_auc": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
            "brier": ((p - y) ** 2).mean(),
        })
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trials = pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet", columns=COLS)
    preds = pd.read_parquet(ROOT / "reports" / "predictions.parquet")[["nctid", "p", "model_label", "label_status", "label_top"]]
    seg_rows, stop_rows = [], []
    for label in ["label_status", "label_top"]:
        d = preds[preds["model_label"] == label].merge(trials, on="nctid", how="left")
        y = d[label].astype(int)

        # 20 most confident misses in each direction
        fail = d[y == 0].nlargest(20, "p").assign(miss="predicted success, trial failed")
        succ = d[y == 1].nsmallest(20, "p").assign(miss="predicted failure, trial succeeded")
        keep = ["miss", "nctid", "p", "phases", "sponsor_class", "lead_sponsor", "overall_status", "stop_reason",
                "why_stopped", "healthy_volunteers", "enrollment", "conditions", "brief_title"]
        pd.concat([fail, succ])[keep].to_csv(OUT / f"errors_confident_{label}.csv", index=False)

        seg_rows += segments(d, label)

        # For trials that were stopped: how low was the predicted success, by reason?
        # A reason the model "sees coming" should have a clearly lower mean prediction.
        stopped = d[d["overall_status"].isin(["TERMINATED", "WITHDRAWN", "SUSPENDED"])]
        completed_mean = d.loc[d["overall_status"] == "COMPLETED", "p"].mean()
        g = stopped.groupby("stop_reason")["p"].agg(n="size", mean_predicted="mean").reset_index()
        g["completed_trials_mean_predicted"] = completed_mean
        g["gap_vs_completed"] = g["mean_predicted"] - completed_mean
        stop_rows.append(g.assign(label=label).sort_values("mean_predicted"))

        print(f"\n== {label}: confident misses")
        for name, part in [("predicted success, failed", fail), ("predicted failure, succeeded", succ)]:
            print(f"  {name}: p range {part['p'].min():.2f}-{part['p'].max():.2f} | "
                  f"sponsor {part['sponsor_class'].value_counts().head(3).to_dict()} | "
                  f"healthy {int((part['healthy_volunteers'] == True).sum())}/20 | "   # noqa: E712
                  f"reasons {part['stop_reason'].value_counts().head(4).to_dict()}")
    seg = pd.DataFrame(seg_rows)
    seg.to_csv(OUT / "error_segments.csv", index=False)
    stops = pd.concat(stop_rows)
    stops.to_csv(OUT / "error_by_stop_reason.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", seg.round(3).to_string(index=False))
    print("\n", stops.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
