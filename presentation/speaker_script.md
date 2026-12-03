# Speaker script

Team 1, AIPI 520 Project 2. This is the same text as the speaker notes in `AIPI520_Project2_Final.pptx`,
collected in one place for rehearsal. If you change a line here, change the slide's notes too.

## Who presents what

| Speaker | Slides | Covers | Target time | Words |
|---|---|---|---|---|
| Debshree Chowdhury | 1–5 | The question, the data, and the two labels | 2:30 | 309 |
| Burak Donbekci | 6–10 | How the models were built, the results, and the follow-up experiments | 3:25 | 493 |
| Hadley McCormack | 11–15 | The benchmark comparison, what the models learned, the checks, and the takeaways | 3:25 | 387 |
| **Total** | 1–15 | | **9:20** | **1189** |

The limit is 10 minutes, so the targets leave about 40 seconds for slide changes and handoffs.
Handoffs happen at the end of slide 5 (Debshree to Burak) and slide 10 (Burak to Hadley).

## Debshree Chowdhury: slides 1–5 (2:30)

### Slide 1: Predicting clinical trial outcomes (~20s)

Hi, we’re Team 1. Our project asks a simple question: on the day a clinical trial is registered, before anyone is enrolled, how well can you predict whether it will succeed?

### Slide 2: Predict the probability that a trial succeeds, using only what’s known when it’s registered (~30s)

Most drugs that go into clinical trials never make it to patients, and a failed Phase 3 trial can cost hundreds of millions of dollars. So our objective was to predict the probability that a trial succeeds using only information available at registration. That last part matters. Anything the registry learns after the trial starts, like how many people actually enrolled, is off limits, because a sponsor wouldn’t have it when making the decision.

### Slide 3: Data (~35s)

We chose the ClinicalTrials.gov API because it lets us filter before downloading. We pulled interventional Phase 1 to 3 trials with one of four registry statuses, then looked up TOP trial IDs missing from the bulk pull. After deduplication, that gave us 133,771 registry records. Within the 2000 to 2019 start window, 102,062 had the status label and 11,416 had a TOP label.

### Slide 4: Two ways to label success (~35s)

There’s no single success field in the registry, so we built two labels and compared them. The status label is the cheap one. Completed means success, and terminated, withdrawn or suspended means failure, with an exception for the 14 trials that stopped early because the drug clearly worked. It covers about 102,000 trials, but it really measures whether a trial finished. The TOP label comes from a published benchmark. It uses results and publications, so it’s closer to whether the drug worked, but it only covers about 11,400 trials.

### Slide 5: The labels disagree (~30s)

The two labels disagree for 22 percent of trials with both labels. Almost every terminated or withdrawn trial is a TOP failure. Among completed trials, 27 percent still have a TOP failure label. That gap is why we evaluate the two labels separately. Burak will walk through how we built the models.

## Burak Donbekci: slides 6–10 (3:25)

### Slide 6: Pipeline (~30s)

Thanks, Debshree. Everything we did is a chain of six scripts. We pull about 134,000 trials from the ClinicalTrials.gov API, and the TOP labels from the benchmark’s GitHub. We flatten each trial into one row and attach both labels. Then we build the features, split by date, and train. The last two steps compare us to a published benchmark and audit our labels against the source records. Every number you’ll see comes out of these scripts.

### Slide 7: Split and features (~50s)

The split was our most important decision. We train on trials that started from 2000 to 2010, tune on 2011 to 2013, and test on 2014 to 2019. We split by date, never at random, because a random split lets the model learn from later trials by the same sponsors, and nobody using this model would have those. For features the rule was simple: it had to be known on the day the trial was registered. So phase, design, eligibility, sponsor, and the text of the titles and criteria. We left out actual enrollment and site counts, because you only know those afterward. And we dropped trials that started after 2019, because the only ones that have finished are the ones that failed fast.

### Slide 8: Models and evaluation (~35s)

We built up from simple to complex, so we could see what each step added. First a baseline that always predicts the average success rate. Then logistic regression, then gradient boosting, then boosting with text. We score them on ROC-AUC for ranking, and on Brier score and calibration, because here the probability itself is what a sponsor would use. Every headline number has a bootstrap interval, so we can tell a real gap from noise. And we tuned only on the validation years.

### Slide 9: Results (~40s)

Here are the test results. Our best model gets 0.68 AUC on the status label and 0.72 on TOP. Both beat the base rate, but the margins are modest, so the model is better at ranking trials as riskier or safer than at calling any one trial. We expected the complex models to help more. Boosting and text together added at most about 0.02 over logistic regression. The grey bars are a deliberate leak check. When we add actual enrollment and site counts, AUC jumps to 0.86. That’s why we’re skeptical of published numbers that high.

### Slide 10: Follow-up experiments (~50s)

After the baseline we ran the follow-ups we had planned. We added each sponsor’s track record and each drug’s history, counting only trials that had already finished when the new one started. Then we tuned on the validation years and refit with those years included. On the status label, AUC moves from 0.68 to 0.70 and the intervals don’t overlap, so that gain is real. On TOP it moves from 0.72 to 0.74, but the intervals overlap, so we don’t claim it. And when we looked at the errors, the model sees enrollment and funding stops coming, but not business decisions, and oncology is where it does worst. Hadley will take it from here.

## Hadley McCormack: slides 11–15 (3:25)

### Slide 11: Comparison with HINT (~45s)

We also ran phase-specific models using the distributed TOP split files. For gradient boosting with text, our ROC-AUC was 0.662, 0.686, and 0.737 for Phases One, Two, and Three. The published HINT values are 0.576, 0.645, and 0.723. Our test counts were 627, 1,654, and 1,146, compared with 627, 1,653, and 1,140 in the paper. HINT was not rerun, so treat these as descriptive comparisons.

### Slide 12: What drives predictions (~40s)

This is what each model relies on, using SHAP values. The two labels learn different things. For the status label, the biggest factor is healthy volunteers. Those are short Phase 1 dosing studies, and they almost always finish. Academic sponsors, oncology and Phase 2 push toward termination. For TOP, industry sponsorship dominates, and oncology and Phase 2 pull the odds down. That’s also why a model trained on one label does poorly on the other. The status model only gets 0.68 on TOP labels, compared with 0.72 for the TOP model.

### Slide 13: Calibration (~35s)

A well-calibrated forecast of 70 percent should correspond to about 70 percent observed success. We fitted Platt scaling on validation predictions. It improved status Brier score from 0.157 to 0.155, but worsened TOP from 0.203 to 0.209. TOP already predicted below the observed test rate, and the correction shifted its average prediction further down.

### Slide 14: Checking the labels (~45s)

In our sample of completed trials, 35 of 40 TOP failures with a reported primary test had no p-value below 0.05. Among TOP successes with a primary test, 19 of 21 had a p-value below 0.05. This is a limited check because significance alone cannot adjudicate a trial outcome and 59 of the 120 records had no primary test to check. Separately, fixing our keyword rules raised stop-reason category agreement from 83 to 97 out of 110 on the same audit sample. The binary labels did not change.

### Slide 15: Takeaways (~40s)

The two labels disagree on more than one in five shared trials. Simple design-only models capture much of the predictive signal. The leakage check shows how much the numbers can rise when we give the model information from after the trial. Sponsor track record and tuning lifted the status model to 0.70, and what it still cannot see coming is a strategic stop, such as a business decision. Our next priority would be to validate on historical registration snapshots, since registry fields can change during a study. Thank you.
