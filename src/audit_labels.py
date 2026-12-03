"""Audit the trials where the two labels disagree: completed, but TOP calls them failures.

Does TOP know something the status label misses (the trial finished but the drug
did not work), or is TOP wrong? For a sample of such trials with posted results
we pull the primary-outcome statistics from ClinicalTrials.gov and draft a
verdict. A control sample of completed trials that TOP calls *successes* goes
through the same rule, so we can compare the two groups instead of reading one
group in isolation.

The automatic verdict is a first pass only. A person checks each row (open the
URL, read the primary outcome) and fills in `reviewer_verdict`.

Input : data/processed/trials.parquet
Output: reports/label_audit.csv          one row per sampled trial
        reports/label_audit_summary.csv  auto-verdict counts per group
Run   : cd src && python audit_labels.py   (~1 min, needs internet)
"""
import re
import time

import numpy as np
import pandas as pd
import requests

from train import REPORTS, ROOT, SEED

API = "https://clinicaltrials.gov/api/v2/studies"
HEADERS = {"User-Agent": "trial-outcome-coursework/0.1"}
N_DISAGREE, N_CONTROL = 80, 40
_P = re.compile(r"(<=|>=|<|>|=)?\s*(\d*\.\d+|\d+(?:\.\d+)?)(?:\s*[eE]\s*-?\s*\d+)?")


def parse_p(s):
    """'< 0.001' -> (0.001, '<'); '= 0.43' -> (0.43, '='); 'NS' -> (None, None)."""
    if not isinstance(s, str):
        return None, None
    m = _P.search(s.replace(",", "."))
    if not m:
        return None, None
    try:
        v = float(m.group(0).lstrip("<>= "))
    except ValueError:
        v = float(m.group(2))
    return v, (m.group(1) or "=")


def fetch_results(ids):
    out = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        r = requests.get(API, headers=HEADERS, timeout=120, params={
            "filter.ids": ",".join(chunk), "pageSize": 50,
            "fields": "NCTId,OutcomeMeasure"})
        r.raise_for_status()
        for s in r.json()["studies"]:
            nid = s["protocolSection"]["identificationModule"]["nctId"]
            out[nid] = s.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        time.sleep(0.5)
    return out


def auto_verdict(measures):
    """Summarise primary-outcome tests. Generous on purpose: any p < 0.05 counts."""
    prim = [m for m in measures if m.get("type") == "PRIMARY"]
    ps, methods = [], set()
    for m in prim:
        for a in m.get("analyses", []):
            v, op = parse_p(a.get("pValue"))
            if v is not None:
                ps.append((v, op))
                methods.add(a.get("nonInferiorityType", "?"))
    sig = any(v < 0.05 or (op in ("<", "<=") and v <= 0.05) for v, op in ps)
    if not prim:
        verdict = "no_primary_results"
    elif not ps:
        verdict = "no_primary_test"        # e.g. single-arm safety / PK studies: nothing to "meet"
    elif sig:
        verdict = "primary_p_below_0.05"
    else:
        verdict = "primary_p_not_below_0.05"
    return {
        "auto_verdict": verdict,
        "n_primary_outcomes": len(prim),
        "n_primary_tests": len(ps),
        "min_primary_p": min((v for v, _ in ps), default=np.nan),
        "test_types": "|".join(sorted(methods)),
        "primary_outcome_1": (prim[0].get("title") or "")[:200] if prim else "",
    }


def main():
    df = pd.read_parquet(ROOT / "data" / "processed" / "trials.parquet")
    pool = df[(df["overall_status"] == "COMPLETED") & df["label_top"].notna() & (df["has_results"] == True)]
    rng = np.random.default_rng(SEED)
    groups = {
        "disagree: completed, TOP failure": pool[pool["label_top"] == 0],
        "control: completed, TOP success": pool[pool["label_top"] == 1],
    }
    sample = []
    for name, g in groups.items():
        n = N_DISAGREE if name.startswith("disagree") else N_CONTROL
        print(f"{name}: {len(g)} trials with posted results, sampling {min(n, len(g))}")
        idx = rng.choice(len(g), size=min(n, len(g)), replace=False)
        sample.append(g.iloc[idx].assign(group=name))
    sample = pd.concat(sample)

    res = fetch_results(sample["nctid"].tolist())
    auto = pd.DataFrame([{"nctid": i, **auto_verdict(res.get(i, []))} for i in sample["nctid"]])
    out = sample[["nctid", "group", "phases", "start_date", "lead_sponsor", "brief_title"]].merge(auto, on="nctid")
    out["url"] = "https://clinicaltrials.gov/study/" + out["nctid"] + "?tab=results"
    out["reviewer_verdict"] = ""   # fill in: met / not_met / no_efficacy_endpoint / unclear
    out["reviewer_notes"] = ""
    out.to_csv(REPORTS / "label_audit.csv", index=False)

    summary = pd.crosstab(out["group"], out["auto_verdict"], margins=True)
    summary.to_csv(REPORTS / "label_audit_summary.csv")
    print(summary)
    print(f"\nwrote {len(out)} rows -> {REPORTS / 'label_audit.csv'}")


if __name__ == "__main__":
    main()
