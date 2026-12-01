# Full-data retraining verification

On December 1, 2026, the pipeline ran against a fresh ClinicalTrials.gov download using commit `dad277c`. It processed 133,824 unique trials and retrieved all 330 missing records requested by the TOP backfill. Training, the TOP benchmark, recalibration, figures, and automated audits all finished.

| Gradient boosting with text | Saved ROC-AUC | Fresh ROC-AUC | Fresh test trials |
|---|---:|---:|---:|
| Status | 0.684 | 0.683 | 35,921 |
| TOP | 0.724 | 0.721 | 3,155 |

Both headline ROC-AUC and Brier scores were recomputed from the fresh predictions. Across ten model configurations, the largest absolute ROC-AUC change was 0.0036. Recalibration improved status Brier score and worsened TOP Brier score.

The label audit in this directory contains automated verdicts for the fresh sample. The manually reviewed stop-reason sample and its rescoring results remain in the parent reports directory. The original reports correspond to the results in the presentation.
