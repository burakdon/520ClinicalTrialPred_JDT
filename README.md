# Clinical trial outcome prediction (AIPI 520, Project 2)

Predict the probability that a clinical trial succeeds, using only what is known when the trial is registered.
This is a working baseline: data pull, two label definitions, features, models, evaluation, figures.

## Run it

```bash
pip install -r requirements.txt
python src/fetch_trials.py bulk     # ~10 min, ~450 MB: closed Phase 1-3 interventional trials from the ClinicalTrials.gov v2 API
python src/fetch_top.py             # TOP benchmark labels (GitHub)
python src/build_dataset.py         # first pass; also writes data/top/missing_ids.txt
python src/fetch_trials.py ids data/top/missing_ids.txt   # the 330 TOP trials not in the bulk pull
python src/build_dataset.py         # flatten + attach both labels -> data/processed/trials.parquet
cd src && python train.py           # ~3 min -> reports/*.csv
python make_figures.py              # -> reports/figures/*.png
```

The first `build_dataset.py` pass lists the TOP trials absent from the bulk pull (their registry status is
"unknown" or still active, so the status filter skipped them); the second pass picks them up once fetched.

## Decisions and why

| Decision | Choice | Reason |
|---|---|---|
| Data source | v2 API, not the 11 GB XML dump | Server-side filtering gets just the 134k trials we need in 10 minutes. The provided notebook parses the legacy XML; the same fields come back as JSON. |
| Population | Interventional, Phase 1-3 (incl. early Phase 1), status Completed / Terminated / Withdrawn / Suspended | A trial still running has no outcome. |
| Label A, "status" | Completed = 1; Terminated / Withdrawn / Suspended = 0; stopped early *for benefit* (regex on `why_stopped`, 14 trials) = 1 | Cheap, covers every closed trial (102k usable). Measures *operational* success. |
| Label B, "TOP" | Published benchmark (Fu et al., HINT): 11.6k Phase 1-3 drug trials labeled success / failure | Closer to "did the drug work", but 9x fewer trials. |
| Split | By start date: train 2000-2010, validate 2011-2013, test 2014-2019 | The use case is predicting future trials. A random split leaks future information about the same sponsors and drug programmes. |
| Drop starts after 2019 | Yes | Recent trials that are already closed are mostly the ones that failed fast; the successes are still running (status success rate falls from 83% to 72% for 2020+ starts). |
| Features | Only registration-time fields | Status, stop reason, results, actual enrollment and the final site list are outcomes, not inputs. |
| Dropped fields | `fda_regulated_drug`, `responsible_party_type` | Added to the registry in 2017 / ~2011, so "is it filled in" encodes the era, which a date split turns into a spurious signal. |

Features (`src/features.py`): phase, design (allocation, masking, intervention model, purpose), arm and
intervention types, counts (arms, interventions, conditions, outcomes, collaborators), eligibility (sex, age
range, healthy volunteers, number and length of criteria), longest primary-outcome time frame, sponsor class
and sponsor experience (number of earlier trials), MeSH condition and intervention terms with their
ancestors, and TF-IDF of title / conditions / interventions / outcomes / criteria.

## Results (test set, trials starting 2014-2019)

| Label | Train / valid / test | Test success rate | Logistic, design | GBM, design | GBM, design + text | GBM + post-hoc fields (leak check) |
|---|---|---|---|---|---|---|
| Status | 47,383 / 18,767 / 35,912 | 79.3% | 0.666 | 0.681 | **0.684** [0.678, 0.692] | 0.855 |
| TOP | 7,046 / 1,215 / 3,155 | 62.3% | 0.719 | 0.720 | **0.724** [0.705, 0.743] | 0.805 |

Numbers are ROC-AUC; brackets are 95% bootstrap intervals. Brier score for the headline models: status
0.157 vs 0.168 for always predicting the base rate; TOP 0.203 vs 0.241. Full table: `reports/metrics.csv`.

What the comparison shows:

- **The two labels disagree on 22% of shared trials.** Almost every terminated or withdrawn trial is a TOP
  failure, but 27% of *completed* trials are TOP failures too. Completion is necessary, not sufficient.
  (`reports/label_agreement.csv`, `figures/label_agreement.png`)
- **A model trained on one label transfers poorly to the other.** Scored against TOP labels, the
  status-trained model gets 0.683 where the TOP-trained model gets 0.724. Scored against status labels, the
  TOP-trained model gets 0.601 where the status-trained model gets 0.684. (`reports/cross_label.csv`)
- **The drivers differ.** Status label: healthy-volunteer studies (short Phase 1 PK work) nearly always
  complete; long follow-up, oncology and academic sponsors raise termination risk. TOP label: industry
  sponsorship dominates, oncology and Phase 2 pull down. (`reports/importance_*.csv`)
- **Text adds almost nothing** over structured design fields, and logistic regression is within ~0.015 AUC
  of gradient boosting. The signal is in a handful of design and sponsor fields.
- **Leakage is easy to commit here.** Adding actual enrollment and site counts lifts status AUC from 0.68 to
  0.86. Any published number in that range deserves a look at its feature list.
- By phase (`reports/metrics_by_phase.csv`): status label is easiest in Phase 1 (0.72) and hardest in
  Phase 2/3 (0.64); TOP label is easiest in Phase 3 (0.74).

## Known limits

- The registry record is the *final* version. Fields we treat as design-time (criteria, outcome lists, arms)
  can be edited during a trial. Removing that would need the registry's version history.
- TOP's success rate climbs with start year (about 35% in 2000 to 65% by 2011-2016), so its train and test
  base rates differ; the TOP model is under-confident on the test set (`figures/calibration.png`).
- TOP labels lean on status themselves (terminated is nearly always failure), so part of what the TOP model
  learns is still termination risk.
- The `why_stopped` reason categories in `build_dataset.py` are regex rules, only spot-checked. They change
  the label for 14 trials; otherwise they are descriptive.
- No hyperparameter search beyond early stopping and a small grid on the logistic `C`.

## Ideas for the next iteration

Sponsor's past success rate (computed only from trials that ended before this one started); drug-level
features (prior approvals, the SMILES strings shipped with TOP); separate models per phase; probability
calibration on the validation years; treating Withdrawn (never enrolled anyone) separately from Terminated;
sensitivity to starting the training window at 2007, when registration became mandatory.
