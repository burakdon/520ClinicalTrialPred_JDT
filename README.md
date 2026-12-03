# Clinical trial outcome prediction (AIPI 520 Project 2)

Team 1: Debshree Chowdhury, Burak Donbekci, Hadley McCormack

Most drugs that enter clinical trials never reach patients, and a single failed Phase 3 trial can cost hundreds of millions of dollars. We want to see how well you can predict a trial's chance of success from what's known on the day it is registered, before anyone is enrolled. This README documents the repository and explains how to run the code. The human-authored project writeup is submitted separately.

## Run it

```bash
pip install -r requirements.txt
python src/fetch_trials.py bulk     # ~10 min, ~450 MB from the ClinicalTrials.gov v2 API
python src/fetch_top.py             # TOP benchmark labels
python src/build_dataset.py         # also lists TOP trials missing from the bulk pull
python src/fetch_trials.py ids data/top/missing_ids.txt
python src/build_dataset.py         # -> data/processed/trials.parquet
cd src
python train.py                     # main models -> reports/
python extras.py                    # TOP's own split vs HINT, recalibration
python audit_labels.py              # label disagreement audit (needs internet)
python audit_stop_reasons.py        # stop-reason rule audit
python make_figures.py              # -> reports/figures/
python experiments.py               # follow-ups: history features, tuning, training window (~20 min)
python error_analysis.py            # where the main models go wrong -> reports/experiments/
```

## Data

The course notebook parses the 11 GB XML dump. The ClinicalTrials.gov v2 API returns the same fields as JSON and filters on the server, so we used it instead and pulled only what we needed: 133,771 interventional Phase 1-3 trials that have finished, meaning their status is Completed, Terminated, Withdrawn or Suspended. A trial that is still running has no outcome yet, so it can't be labeled. (While reading the notebook we also noticed that it never appends to its `interventions` list, so anyone using it as-is gets no intervention data.)

## Two ways to label success

There's no single "success" field in the registry, so we built two labels and compared them.

The status label is the cheap one. A completed trial counts as a success, and a terminated, withdrawn, or suspended one counts as a failure. The exception is the 14 trials whose stop reason says they ended early because the drug clearly worked. This label covers about 102,000 trials, but it measures whether a trial finished not whether the drug worked.

The TOP label comes from the benchmark released with the HINT paper (Fu et al., 2022). It covers about 11,400 drug trials, labeled using results and publications as well as status. That is closer to what we actually care about, but it leaves us with about a ninth of the data.

The two labels disagree on 22% of the trials that have both. Nearly every terminated trial is a TOP failure, as you'd expect, but so are 27% of completed trials.

<img src="reports/figures/label_agreement.png" alt="Label agreement" width="430">

## Setup and features

The split was the most important decision. We split by start date (train on trials that started in 2000-2010, tune on 2011-2013, and test on 2014-2019). Someone using this model would be scoring trials that haven't happened yet, and a random split would let the model learn from later trials by the same sponsors and drug programs. We also dropped trials that started after 2019. The ones that have already finished are mostly the ones that failed quickly, while the successes are still running.

Every feature had to be known at registration: phase, design (randomization, masking, purpose), arms and intervention types, eligibility rules, the length of the primary outcome's follow-up, sponsor type, how many trials the sponsor had run before, MeSH condition and drug terms, and TF-IDF on the titles, outcomes, and eligibility text. We left out the `fda_regulated_drug` and `responsible_party_type` fields. They were added to the registry in 2017 and around 2011, so whether they're filled in mostly tells the model what year it is. With a date split, that becomes a fake signal.

## Results

We worked up from simple to complex: always predicting the training base rate, then logistic regression, then gradient boosting (LightGBM), then adding text. Numbers below are test ROC-AUC with a 95% bootstrap interval for the best model.

| Label | Train / valid / test | Logistic | GBM | GBM + text | Leak check |
|---|---|---|---|---|---|
| Status | 47,383 / 18,767 / 35,912 | 0.666 | 0.681 | 0.684 [0.678, 0.692] | 0.855 |
| TOP | 7,046 / 1,215 / 3,155 | 0.719 | 0.720 | 0.724 [0.705, 0.743] | 0.805 |

Both models beat a baseline that just predicts the average success rate (Brier 0.157 vs 0.168 for status, 0.203 vs 0.241 for TOP), but the margins are modest. The models are better at ranking trials as riskier or safer than at calling any single trial's outcome. We expected the more complex models to help more than they did. Gradient boosting with text added at most about 0.02 AUC over logistic regression, so most of the predictive signal seems to sit in a few design and sponsor fields.

The leak-check column is a deliberate mistake. We added actual enrollment and site counts, which are only known after a trial runs, and AUC jumped from 0.68 to 0.86. It's an easy mistake to make here, and it makes us skeptical of published numbers that high.

The two labels also learn different things. For the status label, healthy-volunteer studies (short Phase 1 dosing work) almost always finish, while long follow-up, oncology and academic sponsors push toward termination. For TOP, industry sponsorship matters most, and oncology and Phase 2 pull the odds down. A model trained on one label does poorly on the other: the status model scores 0.683 on TOP labels against 0.724 for the model trained on TOP.

## How we compare to HINT

Since our split is by date, the numbers above can't be compared directly with published TOP results, so we also retrained on the benchmark's own train/valid/test split, with one model per phase as the HINT paper does.

| Phase | Test trials | HINT (published) | Ours, logistic | Ours, GBM + text |
|---|---|---|---|---|
| I | 627 | 0.576 | 0.681 | 0.662 [0.618, 0.705] |
| II | 1,654 | 0.645 | 0.679 | 0.686 [0.660, 0.711] |
| III | 1,146 | 0.723 | 0.730 | 0.737 [0.701, 0.770] |

We didn't expect this. A plain logistic regression on registry fields did about as well as HINT (a much more complex deep learning model) in Phase 3 (0.730 vs 0.723), and better in Phases 1 and 2 (0.681 vs 0.576 and 0.679 vs 0.645). One caveat is that we didn't re-run HINT ourselves. The HINT numbers come from the published paper. Our Phase II and III test sets had 1,654 and 1,146 trials, compared with 1,653 and 1,140 in the paper. Because the test counts differ, the scores provide a descriptive comparison. An earlier preprint of the paper reports higher numbers, but on a smaller, earlier version of the dataset, so we compared against the published version.

<img src="reports/figures/top_split_vs_hint.png" alt="Our model vs HINT on TOP's split" width="420">

## Calibration

If a model says 70%, about 70% of those trials should succeed. Ours are a bit off. On the test years the status model predicts 85% success on average when the real rate is 79%. We tried Platt scaling fitted on the validation years. It helped the status model (Brier 0.157 to 0.155) but made the TOP model worse (0.203 to 0.209). On the 2014–2019 TOP test set, recalibration lowered the mean predicted success rate from 58.6% to 58.1%, while the observed rate was 62.3%. This increased the average underprediction. We kept the uncalibrated TOP model.

## Checking the labels

Before trusting either model, we wanted to know whether the labels themselves hold up, so we checked both against the source records.

We started with the trials where the two labels disagree: trials that finished, but that TOP counts as failures. Our first worry was that TOP might simply be wrong about them. To check, we took 80 of these trials that had posted results, plus 40 finished trials TOP counts as successes for comparison, and pulled the primary outcome statistics from ClinicalTrials.gov. Of the failures that reported a test on their primary outcome, 35 of 40 found nothing significant at p < 0.05. Of the successes, 19 of 21 did. Therefore, TOP holds up. A lot of trials finish without the drug working, and that's exactly what the status label misses. About half the trials in both groups had no primary test at all, mostly single-arm and safety studies, so our simple rule couldn't judge those.

We also checked our own rules for sorting stop reasons into categories by reading 10 stopped trials from each one. Overall the rules were right 83 times out of 110, but the safety category was a mess with only 1 of the 10 was actually a safety stop. Text like "business decision, not related to safety" was being counted as safety because it contains the word, and our pattern for harm was matching inside pharma. After we fixed those and added a few rules, 97 of 110 were right. That number is slightly optimistic since we fixed the rules while looking at the same trials. The safety category shrank from 2,187 trials to 998. No labels changed because stop reasons only affect the 14 trials that stopped early for benefit.

## Follow-up experiments

After the main results we went back and tried the things we had listed as next steps. The full write-up is in [reports/experiments/README.md](reports/experiments/README.md). The main results above were left as they were.

| Gradient boosting, test ROC-AUC | Status | TOP |
|---|---|---|
| Main result (design + text) | 0.684 [0.678, 0.692] | 0.724 [0.705, 0.743] |
| Design + sponsor and drug history, tuned, refit on train and validation years | 0.704 [0.698, 0.710] | 0.736 [0.718, 0.754] |

- **Sponsor track record and drug history.** For each trial we counted the sponsor's and the drug's earlier trials and how many of them had succeeded, using only trials that had finished before the new one started. Sponsor history helped the status model (0.681 to 0.690 on design features). Drug history added very little.
- **Tuning.** A 40-trial Optuna search on the validation years added 0.003 (status) and 0.008 (TOP).
- **Training window.** Starting the training data in 2005 or 2007 instead of 2000 changed test AUC by at most 0.003.
- **Error analysis.** The status model sees enrollment, funding and logistics stops coming, but not business decisions. It does worst on oncology trials (AUC 0.58, against 0.68 elsewhere).

The status gain is real, since the intervals don't overlap. The TOP gain is within noise. Every choice was made on the validation years, but these runs are extra looks at the test years, so small differences should be read with care.

## What we applied from class

The most important thing we took from class was making the validation match how the model would actually be used. A random split would have given us better numbers, but they wouldn't have meant much. We were also careful about leakage. We checked every feature to make sure it was known when the trial was registered, removed two fields that gave away the year rather than anything about the trial, and kept the leak-check run in our results to show how much a leak can inflate performance. We started with simple baselines before trying anything complex, tuned only on the validation years, and only looked at the test years once for the main results. Because the classes are imbalanced and we care about the probabilities themselves, we reported ROC-AUC, PR-AUC, Brier score, calibration curves and bootstrap intervals instead of just accuracy. We used SHAP to see which features the models relied on. Finally, we checked the labels instead of taking them at face value, which is how we found the stop-reason bug.

## Limits and what we'd do next

- The registry stores each trial's latest version, so fields we treat as design-time (criteria, outcomes,
  arms) may have been edited mid-trial. Fixing that would need the registry's version history.
- TOP's labels lean on status themselves, so part of what the TOP model learns is still termination risk.
- The label audit's p < 0.05 rule is rough (it ignores non-inferiority designs).
- The history features built from TOP labels assume a trial's result was known the day it finished.
  Results are published later than that, so those features are slightly optimistic.

Next we would handle withdrawn trials, which never enrolled anyone, separately, look into why the status
model does so poorly on oncology trials, and rerun the tuned history model with the text features added.
