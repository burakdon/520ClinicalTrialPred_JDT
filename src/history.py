"""Track-record features: what was already known about a trial's sponsor and
drugs on the day the trial started.

Every number here is built only from *other* trials whose information existed
before this trial's start date:
  - "earlier trials"       = trials that had already started
  - "past success rate"    = outcomes of trials that had already finished
                             (completion date earlier than this start date)
A trial never sees its own label, and never sees a trial that finished later.

Caveat: the TOP-label variants assume a finished trial's TOP verdict was known
on its completion date. In reality results are published with a lag, so those
columns are slightly optimistic. The status-label variants do not have this
problem: a registry status is public as soon as the trial closes.
"""
import numpy as np
import pandas as pd

SPONSOR = ["sponsor_done_n", "sponsor_done_rate", "sponsor_top_n", "sponsor_top_rate"]
DRUG = ["n_drug_terms", "drug_prior_trials_max", "drug_prior_trials_min", "drug_prior_phase_max",
        "drug_prior_phase_min", "drug_done_rate_mean", "drug_done_rate_min", "drug_top_rate_mean"]
SHRINK = 5  # pseudo-trials at the base rate: a sponsor with 1 past trial is not "100%"

PHASE_RANK = {"EARLY_PHASE1": 0.5, "PHASE1": 1, "PHASE2": 2, "PHASE3": 3}


def _prior(key, start, when, value, how="sum"):
    """For each row: aggregate `value` over rows with the same key and when < start.

    Rows whose `when` or `value` is missing contribute nothing. Returns (n, agg)
    where agg is the sum or the max of the contributing values (NaN if none).
    """
    start, when, value = (np.asarray(a) for a in (start, when, value))
    key = pd.factorize(np.asarray(key))[0]
    n_out = np.zeros(len(key))
    agg_out = np.full(len(key), np.nan)
    order = np.argsort(key, kind="stable")
    bounds = np.flatnonzero(np.r_[True, key[order][1:] != key[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = order[a:b]
        ok = ~np.isnat(when[rows]) & ~np.isnan(value[rows])
        if not ok.any():
            continue
        srt = np.argsort(when[rows][ok], kind="stable")
        w, v = when[rows][ok][srt], value[rows][ok][srt]
        run = np.cumsum(v) if how == "sum" else np.maximum.accumulate(v)
        idx = np.searchsorted(w, start[rows], side="left")  # strictly earlier than start
        n_out[rows] = idx
        has = idx > 0
        agg_out[rows[has]] = run[idx[has] - 1]
    n_out[np.isnat(start)] = 0
    agg_out[np.isnat(start)] = np.nan
    return n_out, agg_out


def _rate(n, s, base):
    """Success rate shrunk towards the base rate; equals the base rate with no history."""
    return (np.nan_to_num(s) + SHRINK * base) / (n + SHRINK)


def add_history(df, base_status, base_top):
    """Add SPONSOR and DRUG columns. base_* are training-set success rates used for shrinkage."""
    df = df.reset_index(drop=True)
    start = df["start_date"].values.astype("datetime64[ns]")
    done = df["completion_date"].values.astype("datetime64[ns]")
    y_status = df["label_status"].values.astype(float)
    y_top = df["label_top"].values.astype(float)

    # ---- sponsor -----------------------------------------------------------
    key = df["lead_sponsor"].fillna("?").values
    n, s = _prior(key, start, done, y_status)
    df["sponsor_done_n"], df["sponsor_done_rate"] = np.log1p(n), _rate(n, s, base_status)
    n, s = _prior(key, start, done, y_top)
    df["sponsor_top_n"], df["sponsor_top_rate"] = np.log1p(n), _rate(n, s, base_top)

    # ---- drugs: one row per (trial, drug), then back to one row per trial ---
    phase = df["phases"].map(lambda p: max((PHASE_RANK.get(x, np.nan) for x in p.split("|")), default=np.nan)
                             if p else np.nan).values.astype(float)
    terms = df["drug_mesh"].fillna("").str.split("|")
    long = pd.DataFrame({"row": np.repeat(np.arange(len(df)), terms.str.len()), "drug": np.concatenate(terms.values)})
    long = long[long["drug"] != ""].reset_index(drop=True)
    r = long["row"].values
    dk = long["drug"].values
    n_started, _ = _prior(dk, start[r], start[r], np.ones(len(long)))
    _, max_phase = _prior(dk, start[r], start[r], phase[r], how="max")
    n_s, s_s = _prior(dk, start[r], done[r], y_status[r])
    n_t, s_t = _prior(dk, start[r], done[r], y_top[r])
    long["prior_trials"] = np.log1p(n_started)
    long["prior_phase"] = np.nan_to_num(max_phase, nan=0.0)  # 0 = never trialled before
    long["done_rate"] = _rate(n_s, s_s, base_status)
    long["top_rate"] = _rate(n_t, s_t, base_top)
    g = long.groupby("row")
    agg = pd.DataFrame({
        "n_drug_terms": g.size(),
        "drug_prior_trials_max": g["prior_trials"].max(),
        "drug_prior_trials_min": g["prior_trials"].min(),   # the least-studied drug in the trial
        "drug_prior_phase_max": g["prior_phase"].max(),
        "drug_prior_phase_min": g["prior_phase"].min(),
        "drug_done_rate_mean": g["done_rate"].mean(),
        "drug_done_rate_min": g["done_rate"].min(),
        "drug_top_rate_mean": g["top_rate"].mean(),
    })
    for c in DRUG:  # trials with no MeSH drug term stay NaN (26%): the models treat that as "unknown"
        df[c] = agg[c].reindex(np.arange(len(df))).values
    df["n_drug_terms"] = df["n_drug_terms"].fillna(0)
    return df
