# Follow-up experiments (2 Dec 2026)

The five items listed as "next steps" in the main README, run on the same data and the same date split.
Nothing in `reports/` outside this folder was changed, so the numbers in the presentation still stand.

Every choice below was made on the 2011-2013 validation years. Test-year numbers (2014-2019 starts) are
shown for each option, but were not used to pick anything. They are still extra looks at the test set, so
read small differences with that in mind.

```bash
cd src
python experiments.py       # ablation, training window, tuning (~20 min)
python error_analysis.py    # uses the saved headline predictions
```

## What moved the result

Test ROC-AUC, gradient boosting on design features (no text):

| Step | Status label | TOP label |
|---|---|---|
| Baseline (as in the presentation, design only) | 0.681 | 0.720 |
| + sponsor track record | 0.690 | 0.720 |
| + drug history | 0.684 | 0.724 |
| + both | 0.691 | 0.724 |
| + tuned on validation (40 trials) | 0.694 | 0.732 |
| + refit on train and validation years | **0.704** [0.698, 0.711] | **0.736** [0.718, 0.754] |

For reference, the presentation's headline models (design + text) score 0.684 [0.678, 0.692] and
0.724 [0.705, 0.743].

- **Status label: a real gain.** 0.684 to 0.704, and the intervals do not overlap. Most of it comes from the
  sponsor's track record and from refitting on three more recent years.
- **TOP label: within noise.** 0.724 to 0.736, but the intervals overlap heavily. With 3,155 test trials we
  cannot claim an improvement.
- Logistic regression benefits too: 0.666 to 0.679 (status) and 0.719 to 0.730 (TOP) with the history features.

## 1. Sponsor track record (`src/history.py`)

For each trial: how many of the sponsor's trials had already finished before this one started, and what
share of them succeeded (shrunk towards the base rate so one past trial does not read as 100%). Only trials
with a completion date earlier than this trial's start date count. Checked against a brute-force
calculation on 300 random trials: zero mismatches.

## 2. Drug-level features (`src/history.py`, `drug_mesh` column in `build_dataset.py`)

- **Drug history:** number of earlier trials of the same drug (MeSH term), the highest phase the drug had
  already reached, and the past success rate of its finished trials. 74% of trials have a MeSH drug term.
  Small effect: +0.003 (status), +0.004 (TOP).
- **Drug structures:** character n-grams of the SMILES strings shipped with TOP. This made the TOP model
  worse (0.720 to 0.713). We had no chemistry library, so this is a crude fingerprint, and TOP's
  name-to-structure matching looks noisy (some drugs carry another drug's structure). Not used.

## 3. Hyperparameter tuning

Optuna, 40 trials per label, maximising validation AUC, with the untuned settings as the first trial.
Both searches chose a lower learning rate and far fewer features per tree than our defaults
(`best_params.json`). Gain on test: +0.003 (status), +0.008 (TOP). For logistic regression a wider grid
with L1 and L2 penalties changed nothing meaningful.

## 4. Training window

Starting the training data in 2005 or 2007 instead of 2000 changes test AUC by at most 0.003 in either
direction, on both labels, even though 2007 keeps only half the training trials (`training_window.csv`).
The choice of 2000 was not driving any result. Older trials neither help nor hurt.

## 5. Error analysis (headline models from the presentation)

- **Status, predicted success but stopped:** all 20 of the most confident misses (p of 0.98 or more) are
  industry-run healthy-volunteer Phase 1 studies. Their stated reasons are mostly business decisions,
  uncategorised, or not given at all. Nothing in the design signals these.
- **Status, predicted failure but completed:** 19 of 20 are trials in patients run by non-industry sponsors.
- **The model sees operational failures coming, not strategic ones.** Among stopped trials, mean predicted
  success is lowest for logistics, enrollment and funding stops (0.79, against 0.86 for completed trials)
  and highest for business and COVID stops (0.83 to 0.84). Efficacy and safety stops sit in between (0.82).
- **Oncology is the weak spot for the status model:** AUC 0.58 (0.68 elsewhere), and it over-predicts
  success by 11 points (78% predicted, 68% actual).
- **The TOP model under-predicts Phase 3:** 65% predicted against 75% actual.
- **TOP, predicted success but failed:** all 20 are industry trials, and half of them ran to completion,
  which is the "finished but did not work" case the status label cannot see.

Files: `errors_confident_label_*.csv` (the 40 trials per label), `error_segments.csv`,
`error_by_stop_reason.csv`.

## Caveats

- The TOP-based history columns assume a finished trial's TOP verdict was known on its completion date.
  Results are really published with a lag, so those columns are slightly optimistic. The status-based
  columns do not have this problem.
- The refit model has no validation score of its own (the validation years are in its training data). The
  number of trees is carried over from the tuned model, times 1.15.
- These runs use design features only. Adding text to the history model gave 0.693 (status) and 0.726
  (TOP) before tuning; the tuned and refit versions with text were not run.
