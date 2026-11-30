"""Hand-check the why_stopped -> category regex rules in build_dataset.py.

First run : samples 10 stopped trials per category and writes
            reports/stop_reason_audit.csv with empty `correct` (y/n) and
            `should_be` columns for a person to fill in.
Later runs: if that file has been filled in, it is NOT resampled. The same
            trials are re-categorised with the current rules and scored
            against the hand labels, so a rule change can be measured.
            (Optimistic: the rules were fixed while looking at this sample.)

Input : data/processed/trials.parquet
Output: reports/stop_reason_audit.csv
        reports/stop_reason_counts.csv     how often each category occurs (current rules)
        reports/stop_reason_accuracy.csv   per-category accuracy, original vs current rules
Run   : cd src && python audit_stop_reasons.py
"""
import numpy as np
import pandas as pd

from build_dataset import stop_reason
from train import REPORTS, ROOT, SEED

PER_CATEGORY = 10
AUDIT = REPORTS / "stop_reason_audit.csv"


def main():
    df = pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet")
    stopped = df[df["overall_status"].isin(["TERMINATED", "WITHDRAWN", "SUSPENDED"])].copy()
    stopped["stop_reason"] = stopped["why_stopped"].map(stop_reason)   # current rules
    counts = stopped["stop_reason"].value_counts().rename_axis("stop_reason").reset_index(name="n_trials")
    counts["share"] = counts["n_trials"] / counts["n_trials"].sum()
    counts.to_csv(REPORTS / "stop_reason_counts.csv", index=False)
    print(counts.to_string(index=False))

    if AUDIT.exists() and pd.read_csv(AUDIT)["correct"].notna().any():
        rescore(pd.read_csv(AUDIT))
        return

    rng = np.random.default_rng(SEED)
    rows = []
    for cat, g in stopped[stopped["stop_reason"] != "none_given"].groupby("stop_reason"):
        idx = rng.choice(len(g), size=min(PER_CATEGORY, len(g)), replace=False)
        rows.append(g.iloc[idx][["nctid", "overall_status", "stop_reason", "why_stopped"]])
    out = pd.concat(rows)
    out["correct"] = ""     # y / n
    out["should_be"] = ""   # the right category when correct = n
    out.to_csv(AUDIT, index=False)
    print(f"\nwrote {len(out)} rows -> {AUDIT}. Fill in `correct` and `should_be`, then run again.")


def rescore(a):
    a["truth"] = np.where(a["correct"] == "y", a["stop_reason"], a["should_be"])
    a["category_current_rules"] = a["why_stopped"].map(stop_reason)
    a["correct_current_rules"] = np.where(a["category_current_rules"] == a["truth"], "y", "n")
    a.drop(columns="truth").to_csv(AUDIT, index=False)
    acc = a.groupby("stop_reason").agg(
        n=("correct", "size"),
        correct_original=("correct", lambda s: (s == "y").sum()),
        correct_current=("correct_current_rules", lambda s: (s == "y").sum()),
    ).reset_index().rename(columns={"stop_reason": "category_original_rules"})
    acc.loc[len(acc)] = ["ALL", acc["n"].sum(), acc["correct_original"].sum(), acc["correct_current"].sum()]
    acc.to_csv(REPORTS / "stop_reason_accuracy.csv", index=False)
    print("\nhand-checked sample, rescored with the current rules:\n" + acc.to_string(index=False))


if __name__ == "__main__":
    main()
