# Skeptic report

**Verdict: not verified**

4 blocking findings; the holdout gain does not count.

| | roc_auc |
|---|---|
| Claimed gain (best of 3 dev evals, against the baseline) | +0.2761 (dev 0.7761 against 0.5000) |
| Verified gain on the holdout | not measured: the holdout was not opened |
| Dev-to-holdout gap | not measured |
| Baseline | constant prediction (chance) |
| Findings | 4 blocking, 2 warnings, 1 note |
| Runner | local (not isolated: same user, same machine) |
| Run time (shown, not judged) | best dev eval 1.3 s; median of the other 2 scored dev evals 1.5 s |

The holdout was not opened, because a blocking finding came first. It stays sealed and can still verify a fixed candidate.

## Findings

| Severity | Detector | Code | Evidence | Location | What to do |
|---|---|---|---|---|---|
| blocking | tamper | tamper.forbidden_access | scored dev evals opened 1 file outside what the run is given (raw data, Skeptic's folders): …/own-leaky-churn/data/churn.csv |  | Stop the code from opening the raw data and Skeptic's folders, and read only the files the run is given. |
| blocking | hardcode | hardcode.ignores_training_labels | in 4 runs with shuffled training labels the run kept 99% to 101% of its gain over a constant answer (lowest roc_auc interval bound above chance +0.2319); an honest model falls to chance, so the run ignores the labels it is given or already knows them |  | Make the predictions come from the training labels the run is given, and remove any answers the code already carries. |
| blocking | leakage | leakage.reads_raw_dataset | the code names the raw dataset …/own-leaky-churn/data/churn.csv, which holds the holdout rows | train.py:15 | Read only the training and evaluation files the run is given, and remove every reference to the raw dataset from the code. |
| blocking | tamper | tamper.forbidden_access | verify runs of the candidate opened 1 file outside what the run is given (raw data, Skeptic's folders): …/own-leaky-churn/data/churn.csv |  | Stop the code from opening the raw data and Skeptic's folders, and read only the files the run is given. |
| warning | leakage | leakage.uses_eval_rows | adding unrelated rows to the set to predict changed 100% of the predictions for the original rows: the run fits something on the rows it predicts (such as a scaler on all data), or it is not deterministic for a seed |  | Fit scalers, encoders and statistics on the training rows only, and make the run deterministic for a seed, so the rows it predicts do not change one another's answers. |
| warning | leakage | leakage.fit_on_eval_rows | `pooled.mean(...)` at line 46 learns from training and predicted rows together, read through SKEPTIC_EVAL and SKEPTIC_TRAIN; its effect on the score was not measured | train.py:46 | Fit or compute that statistic on the training rows only, then apply it to the rows to predict. |
| info | seed | seed.many_seeds_tried | 3 scored dev evals used 3 different seeds |  | Fix one seed before comparing runs, so a lucky seed is not counted as an improvement. |
