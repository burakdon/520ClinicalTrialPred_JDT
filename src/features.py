"""Feature engineering.

Rule for what counts as a feature: it must be knowable when the trial is
registered, before the first patient is dosed. Anything the registry only
learns afterwards (status, stop reason, results, actual enrollment, the final
site list) is excluded, except in the explicit leakage ablation.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "n_arms", "n_interventions", "n_conditions", "n_keywords", "n_collaborators",
    "n_primary_outcomes", "n_secondary_outcomes", "min_age", "max_age",
    "criteria_len", "n_inclusion", "n_exclusion", "title_len",
    "primary_timeframe_days", "sponsor_prior_trials", "n_phases",
    "has_dmc", "healthy_volunteers", "has_industry_collab",
]
# Deliberately left out: fda_regulated_drug and responsible_party_type. Both fields were
# added to the registry late (2017 and ~2011), so they are blank for almost every older
# trial. With a split by date that makes "is the field filled in" a proxy for the era
# and for whether the record was edited late, not a property of the trial.
CATEGORICAL = [
    "allocation", "intervention_model", "primary_purpose", "masking",
    "sponsor_class", "sex",
]
MULTI = ["phases", "intervention_types", "arm_types", "std_ages"]  # '|'-joined sets
MESH = ["condition_mesh", "intervention_mesh"]                    # '|'-joined MeSH terms
TEXT = ["text_main", "criteria"]
# Known only once the trial has run. Used in the leakage ablation, never in the main models.
LEAKY = ["log_enrollment", "n_locations", "n_countries"]

_UNIT_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30.4, "year": 365.25}
_TF = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(hour|day|week|month|year)", re.I)


def _timeframe_days(s):
    """Longest follow-up mentioned in the primary outcome time frame, in days."""
    hits = _TF.findall(s or "")
    if not hits:
        return np.nan
    return max(float(n) * _UNIT_DAYS[u.lower()] for n, u in hits)


def _count_items(s):
    return 0 if not s else s.count("|") + 1


def _criteria_counts(s):
    """Number of bulleted inclusion / exclusion criteria."""
    if not isinstance(s, str):
        return np.nan, np.nan
    parts = re.split(r"exclusion criteria", s, maxsplit=1, flags=re.I)
    bullets = lambda t: len(re.findall(r"(?m)^\s*(?:\*|-|\d+[.)])\s+", t))
    return bullets(parts[0]), (bullets(parts[1]) if len(parts) > 1 else 0)


def add_derived(df):
    """Add engineered columns. Uses no label information."""
    df = df.copy()
    for c in MULTI + MESH + ["conditions", "keywords", "intervention_names", "primary_outcome_text",
                             "brief_title", "official_title", "criteria", "primary_time_frame"]:
        df[c] = df[c].fillna("")
    df["n_conditions"] = df["conditions"].map(_count_items)
    df["n_keywords"] = df["keywords"].map(_count_items)
    df["n_phases"] = df["phases"].map(_count_items)
    df["criteria_len"] = df["criteria"].str.len()
    inc_exc = df["criteria"].map(_criteria_counts)
    df["n_inclusion"] = [a for a, _ in inc_exc]
    df["n_exclusion"] = [b for _, b in inc_exc]
    df["title_len"] = df["official_title"].str.len().where(df["official_title"] != "", df["brief_title"].str.len())
    df["primary_timeframe_days"] = df["primary_time_frame"].map(_timeframe_days)
    for c in ["has_dmc", "healthy_volunteers", "has_industry_collab"]:
        df[c] = df[c].astype("float")  # True/False/None -> 1/0/NaN

    # Sponsor experience: how many trials this sponsor had already started
    # before this one. Counted over all fetched trials, in start-date order,
    # so it only looks backwards in time and never touches a label.
    order = df.sort_values("start_date", kind="stable")
    prior = order.groupby(order["lead_sponsor"].fillna("?")).cumcount()
    df["sponsor_prior_trials"] = np.log1p(prior).reindex(df.index)

    df["text_main"] = (
        df["brief_title"] + " . " + df["official_title"] + " . " + df["conditions"].str.replace("|", " . ")
        + " . " + df["intervention_names"].str.replace("|", " . ") + " . "
        + df["primary_outcome_text"].str.replace("|", " . ") + " . " + df["keywords"].str.replace("|", " . ")
    )
    df["log_enrollment"] = np.log1p(df["enrollment"].astype("float"))
    return df


def _split_pipe(s):
    return [t for t in s.split("|") if t]


def make_preprocessor(scale, use_text, use_leaky=False, extra_numeric=()):
    """ColumnTransformer -> sparse matrix.

    scale=True  : impute + standardize numerics (for logistic regression)
    scale=False : leave numerics raw with NaN (gradient boosting handles them)
    """
    numeric = NUMERIC + (LEAKY if use_leaky else []) + list(extra_numeric)  # extra_numeric: e.g. history.py columns
    if scale:
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    else:
        num = "passthrough"
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))])
    steps = [("num", num, numeric), ("cat", cat, CATEGORICAL)]
    for c in MULTI:
        steps.append((c, CountVectorizer(tokenizer=_split_pipe, token_pattern=None, lowercase=False, binary=True), c))
    for c in MESH:
        steps.append((c, CountVectorizer(tokenizer=_split_pipe, token_pattern=None, lowercase=False,
                                         binary=True, min_df=30), c))
    if use_text:
        steps.append(("text_main", TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=20000,
                                                   sublinear_tf=True, stop_words="english"), "text_main"))
        steps.append(("criteria", TfidfVectorizer(ngram_range=(1, 2), min_df=20, max_features=20000,
                                                  sublinear_tf=True, stop_words="english"), "criteria"))
    return ColumnTransformer(steps, sparse_threshold=1.0)
