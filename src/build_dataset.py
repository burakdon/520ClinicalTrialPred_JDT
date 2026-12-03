"""Flatten raw API records into one row per trial and attach both label sets.

Input : data/raw/studies_*.jsonl.gz, data/top/*.csv
Output: data/processed/trials.parquet

Two labels per trial (either can be missing):
  label_status : derived by us from overall_status + why_stopped
                 1 = completed (or stopped early for benefit), 0 = terminated / withdrawn / suspended
  label_top    : from the TOP benchmark (Fu et al.), 1 = trial judged a success
"""
import glob
import gzip
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TOP = ROOT / "data" / "top"
OUT = ROOT / "data" / "processed"

SEP = "|"


def join(xs):
    return SEP.join(str(x).replace(SEP, " ") for x in xs if x)


def age_years(s):
    """'18 Years' -> 18.0, '6 Months' -> 0.5"""
    if not s:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(\w+)", s)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).lower()
    per_year = {"year": 1, "month": 12, "week": 52.18, "day": 365.25, "hour": 8766, "minute": 525960}
    for k, v in per_year.items():
        if unit.startswith(k):
            return n / v
    return None


def flatten(s):
    p = s.get("protocolSection", {})
    d = s.get("derivedSection", {})
    ident = p.get("identificationModule", {})
    status = p.get("statusModule", {})
    spons = p.get("sponsorCollaboratorsModule", {})
    over = p.get("oversightModule", {})
    cond = p.get("conditionsModule", {})
    design = p.get("designModule", {})
    dinfo = design.get("designInfo", {})
    arms = p.get("armsInterventionsModule", {})
    outc = p.get("outcomesModule", {})
    elig = p.get("eligibilityModule", {})
    locs = p.get("contactsLocationsModule", {}).get("locations", [])
    cb = d.get("conditionBrowseModule", {})
    ib = d.get("interventionBrowseModule", {})
    interventions = arms.get("interventions", [])
    arm_groups = arms.get("armGroups", [])
    prim = outc.get("primaryOutcomes", [])
    return {
        "nctid": ident.get("nctId"),
        # ---- outcome-side fields: labels only, never features ----
        "overall_status": status.get("overallStatus"),
        "why_stopped": status.get("whyStopped"),
        "has_results": s.get("hasResults"),
        "completion_date": status.get("completionDateStruct", {}).get("date"),
        # ---- known only after the trial ran (leakage ablation only) ----
        "enrollment": design.get("enrollmentInfo", {}).get("count"),
        "enrollment_type": design.get("enrollmentInfo", {}).get("type"),
        "n_locations": len(locs),
        "n_countries": len({l.get("country") for l in locs if l.get("country")}),
        # ---- design-time fields ----
        "start_date": status.get("startDateStruct", {}).get("date"),
        "first_submit_date": status.get("studyFirstSubmitDate"),
        "brief_title": ident.get("briefTitle"),
        "official_title": ident.get("officialTitle"),
        "lead_sponsor": spons.get("leadSponsor", {}).get("name"),
        "sponsor_class": spons.get("leadSponsor", {}).get("class"),
        "n_collaborators": len(spons.get("collaborators", [])),
        "has_industry_collab": any(c.get("class") == "INDUSTRY" for c in spons.get("collaborators", [])),
        "responsible_party_type": spons.get("responsibleParty", {}).get("type"),
        "has_dmc": over.get("oversightHasDmc"),
        "fda_regulated_drug": over.get("isFdaRegulatedDrug"),
        "conditions": join(cond.get("conditions", [])),
        "keywords": join(cond.get("keywords", [])),
        "phases": join(design.get("phases", [])),
        "allocation": dinfo.get("allocation"),
        "intervention_model": dinfo.get("interventionModel"),
        "primary_purpose": dinfo.get("primaryPurpose"),
        "masking": dinfo.get("maskingInfo", {}).get("masking"),
        "n_arms": len(arm_groups),
        "arm_types": join(sorted({a.get("type") for a in arm_groups if a.get("type")})),
        "n_interventions": len(interventions),
        "intervention_types": join(sorted({i.get("type") for i in interventions if i.get("type")})),
        "intervention_names": join(i.get("name") for i in interventions),
        "n_primary_outcomes": len(prim),
        "n_secondary_outcomes": len(outc.get("secondaryOutcomes", [])),
        "primary_outcome_text": join(o.get("measure") for o in prim),
        "primary_time_frame": join(o.get("timeFrame") for o in prim),
        "criteria": elig.get("eligibilityCriteria"),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "sex": elig.get("sex"),
        "min_age": age_years(elig.get("minimumAge")),
        "max_age": age_years(elig.get("maximumAge")),
        "std_ages": join(elig.get("stdAges", [])),
        "condition_mesh": join(m.get("term") for m in cb.get("meshes", []) + cb.get("ancestors", [])),
        "intervention_mesh": join(m.get("term") for m in ib.get("meshes", []) + ib.get("ancestors", [])),
        # The drugs themselves, without their parent classes. Not a model feature on its own:
        # history.py uses it to look up each drug's earlier trials.
        "drug_mesh": join(m.get("term") for m in ib.get("meshes", [])),
    }


# --- why_stopped -> reason category (rule-based, first match wins) -----------
NEGATION = re.compile(r"\b(not|no|never|neither|nor|unmet|fail\w*|lack\w*|unlikely|futil\w*|insufficient|unable|low|poor)\b|n't", re.I)
BENEFIT = re.compile(
    r"\b(met|reached|achieved|demonstrated)\b.{0,40}\b(end ?points?|objectives?|efficacy|superiority)"
    r"|overwhelming (efficacy|benefit)|early (efficacy|success)|efficacy (was )?(demonstrated|established|shown)"
    r"|positive (interim|efficacy)|stopp?ed (early )?for (efficacy|benefit)",
    re.I,
)
REASONS = [
    ("safety", r"safety|toxicit|adverse|side effect|risk[- ]benefit|benefit[- ]risk|tolerab|death|\bharm"),  # \b: not "pharma"
    ("enrollment", r"enrol|accru|recruit|(no|few|insufficient|lack of|not enough) (eligible )?(patient|subject|participant)|"
                   r"low (number|rate)|patient population"),
    ("efficacy", r"efficacy|futil|ineffective|no (significant )?(benefit|effect|difference)|lack of (response|effect)|"
                 r"(end ?point|objective).{0,25}\bnot\b|\bnot (meet|met|reach|achieve)|interim analysis|dsmb|dmc|data monitoring"),
    ("covid", r"covid|pandemic|sars-cov"),
    ("funding", r"fund|financ|budget|grant|money|resource|loss of .{0,20}support"),
    ("business", r"business|sponsor|strateg|commercial|company|portfolio|corporate|priorit|development (was |has been )?"
                 r"(discontinu|stopp|halt|terminat)|(stop|discontinu|halt)\w* (the )?development|market|acqui|merg|administrative|"
                 r"management decision"),
    ("logistics", r"suppl|drug (un)?availab|availability|manufactur|investigator|\bpi\b|staff|personnel|site|"
                  r"left|relocat|moved|equipment|logistic|expir|shortage|technical|malfunction|recall|specification|formulat"),
    ("regulatory", r"fda|regulat|irb|ethic|approval|authorit|\bema\b|clinical hold"),
    ("design_change", r"protocol|design|amend|redesign|replaced|new study|another study|superseded|standard of care"),
]
REASONS = [(name, re.compile(rx, re.I)) for name, rx in REASONS]


# "Sponsor decision, not due to any safety concerns": a reason that is explicitly
# ruled out must not decide the category. Found by the hand audit
# (audit_stop_reasons.py): before this, 9 of 10 sampled "safety" stops were not safety.
RULED_OUT = re.compile(
    r"\b(not|unrelated|no|nor|without|neither)\b[^.;]{0,40}?\b(safety|efficacy|toxicit\w*|tolerab\w*)"
    r"(\s*(,|or|and|/|nor)\s*(any\s+)?(safety|efficacy|toxicit\w*|tolerab\w*))*"
    r"(\s+(concerns?|reasons?|issues?|findings?|problems?|signals?))?",
    re.I,
)


def stop_reason(text):
    if not isinstance(text, str) or not text.strip():
        return "none_given"
    if BENEFIT.search(text) and not NEGATION.search(text):
        return "benefit"
    text = RULED_OUT.sub(" ", text)
    for name, rx in REASONS:
        if rx.search(text):
            return name
    return "other"


def status_label(row):
    st = row["overall_status"]
    if st == "COMPLETED":
        return 1.0
    if st in ("TERMINATED", "WITHDRAWN", "SUSPENDED"):
        # Stopping early because the drug clearly worked is not a failure.
        return 1.0 if row["stop_reason"] == "benefit" else 0.0
    return float("nan")  # still running / unknown: no outcome yet


def load_top():
    frames = []
    for f in sorted(glob.glob(str(TOP / "phase_*.csv"))):
        name = Path(f).stem  # phase_II_train
        _, phase, split = name.split("_")
        t = pd.read_csv(f, usecols=["nctid", "label"])
        t["top_phase"], t["top_split"] = phase, split
        frames.append(t)
    top = pd.concat(frames, ignore_index=True)
    # Phase 1/2 or 2/3 trials appear in two phase files. Keep one row per trial;
    # if the copies disagree on split, prefer test > valid > train so a trial
    # never sits in train while also being scored in test.
    rank = {"test": 0, "valid": 1, "train": 2}
    top["_r"] = top["top_split"].map(rank)
    n_conflict = (top.groupby("nctid")["label"].nunique() > 1).sum()
    top = top.sort_values("_r").drop_duplicates("nctid").drop(columns="_r")
    print(f"TOP: {len(top)} unique trials ({n_conflict} with conflicting labels across phase files)")
    return top.rename(columns={"label": "label_top"})


def main():
    rows, seen = [], set()
    for f in sorted(glob.glob(str(RAW / "studies_*.jsonl.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = flatten(json.loads(line))
                if r["nctid"] and r["nctid"] not in seen:
                    seen.add(r["nctid"])
                    rows.append(r)
        print(f"{Path(f).name}: {len(rows)} trials so far", flush=True)
    df = pd.DataFrame(rows)

    for c in ["start_date", "first_submit_date", "completion_date"]:
        # API dates are 'YYYY-MM' or 'YYYY-MM-DD'
        df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")

    df["stop_reason"] = df["why_stopped"].map(stop_reason)
    df.loc[df["overall_status"] == "COMPLETED", "stop_reason"] = "completed"
    df["label_status"] = df.apply(status_label, axis=1)

    top = load_top()
    # TOP trials whose registry status is not one of the four closed ones are not in
    # the bulk pull. List them so `fetch_trials.py ids` can fetch them, then re-run this.
    missing = sorted(set(top["nctid"]) - set(df["nctid"]))
    (TOP / "missing_ids.txt").write_text("\n".join(missing))
    print(f"TOP trials not in the raw data: {len(missing)} (listed in data/top/missing_ids.txt)")
    df = df.merge(top, on="nctid", how="left")

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "trials.parquet", index=False)
    print(f"\nwrote {len(df)} trials -> {OUT / 'trials.parquet'}")
    print("status label:", df["label_status"].value_counts(dropna=False).to_dict())
    print("TOP label   :", df["label_top"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
