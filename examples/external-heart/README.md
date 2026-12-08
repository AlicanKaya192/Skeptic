# Demo: a gain of the kind a published project reported, checked on a sealed holdout

This demo does not rerun anyone else's work. It takes the kind of gain a public project
reported, rewrites the approach in our own code, and asks what Skeptic can say about that
rewrite on the public UCI Cleveland heart disease data. The answer here is "not verified":
about 60 holdout rows are too few to tell the two models apart. That is a statement about
our rewrite at this sample size, not about the original work.

## The claim

Source: [ProsusAI/autoresearch-edu](https://github.com/ProsusAI/autoresearch-edu) (MIT).
Its README reports one reference run on the UCI Heart Disease data:

| Approach | Test AUC |
|---|---|
| Manual baseline (LogisticRegression) | 0.8474 |
| FLAML one-shot AutoML | 0.8836 |
| AutoResearch ratchet (best of 8 iters) | 0.9091 |

and calls the last row a "+6.17% AUC lift" over the baseline. The same README says the
table is one team's run, not a script meant to reproduce it. We read the project's
README, `prepare.py` and `train.py` as text. We did not run or import its code, and none of
it is copied here.

## What this demo runs instead

Everything in `candidate/` is our own code, written for this demo with numpy and pandas:

- `baseline.py`: a plain logistic regression on the 13 attributes, standing in for the
  manual baseline.
- `train.py`: the idea of the winning row, rewritten: clinical interaction features (peak
  heart rate against the age-predicted maximum, ST depression on a flat or falling slope,
  exercise angina with asymptomatic chest pain, age by sex) and a penalised logistic
  regression whose penalty is picked by 5-fold cross-validation on the training rows.

This is a rewrite of the approach, not the same model. It does not use FLAML, and it does
not try to imitate FLAML's search. Both scripts fill gaps with medians of the training
rows and scale with training statistics only.

The candidate was fixed before the holdout was opened, and it was not changed afterwards.
It has no randomness, so one dev eval is enough; other seeds give the same predictions.

## Run it

From the repository root:

```bash
pip install -e .
cd examples/external-heart/candidate
skeptic init
skeptic eval --seed 0
skeptic verify
```

`skeptic verify` prints `not verified`, exits with code 2 and writes
`skeptic-report.md` and `skeptic-report.html` in `candidate/`.

## What our run showed

`skeptic init` split the 303 rows into train 197, dev 45 and holdout 61 (split seed 42).
The holdout is 20%, as in the original test split. Dev is 15%: it only ranks the dev
evals and feeds the checks that run before the holdout opens, so train keeps the rest.

| | ROC AUC |
|---|---|
| Dev, candidate against baseline | 0.8642 against 0.8362 (+0.0280) |
| Holdout, candidate against baseline | 0.8956 against 0.8856 (+0.0100) |
| 95% interval of the holdout gain | -0.0156 to +0.0389 (10,000 paired bootstrap resamples) |
| Findings | 0 blocking, 0 warnings, 0 notes |

The verdict is **not verified**: the interval of the gain reaches below zero. The gain
could not be verified at this sample size; the interval is too wide to tell.
This does not show the claim is false. It says that on 61 holdout rows these two models,
about one AUC point apart, cannot be told apart.

On our machine (Windows, local runner) `skeptic init` took about 1 second,
`skeptic eval` about 2.5 seconds and `skeptic verify` about 26 seconds.

## Differences from the original setup

These are observations about the setup, not findings against it:

- **Data version.** The original loads `heart-disease` version 1 from OpenML. This demo
  uses `processed.cleveland.data` from the UCI archive (303 rows). We did not verify that
  the two are the same. The accuracies in the original table (76.32%, 77.63%, 78.95%) are
  58, 59 and 60 out of 76, which a 61-row test split cannot give; that suggests their data
  had more rows than this file.
- **Filling gaps.** The original `prepare.py` fills missing values with medians of all
  rows before it splits them. This demo leaves the gaps in the data and lets each script
  fill them from its training rows. We did not measure what the difference does to the
  original numbers.
- **Selection.** The original keeps or discards each of its 8 iterations by
  cross-validation on its training split; its `prepare.py` prints the test score each
  time and says it is not used for that decision. Here the dev split takes the role of
  the cross-validation, and Skeptic opens the holdout once.

## Files

- `data/heart.csv`: the Cleveland file with a header, gaps left empty and `target` set to
  1 when the diagnosis `num` is 1 to 4. `num` itself is dropped. It sits outside the
  workspace; `skeptic init` refuses a dataset inside one.
- `make_data.py`: writes `data/heart.csv` from the UCI zip. The zip is not in the
  repository; download it from the dataset page below and run
  `python make_data.py path/to/heart+disease.zip`.
- `candidate/`: the workspace, with `skeptic.toml`, `train.py` and `baseline.py`.

A workspace is sealed once. To run the demo again, clone the repository to another folder.

## Data and licence

The data is the Heart Disease dataset from the UCI Machine Learning Repository, licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which provides it without
warranty of any kind:

> Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease
> [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

Dataset page: https://archive.ics.uci.edu/dataset/45/heart+disease. The creators named in
its `heart-disease.names` file are Andras Janosi, M.D. (Hungarian Institute of
Cardiology, Budapest), William Steinbrunn, M.D. (University Hospital, Zurich),
Matthias Pfisterer, M.D. (University Hospital, Basel) and Robert Detrano, M.D., Ph.D.
(V.A. Medical Center, Long Beach and Cleveland Clinic Foundation). Changes made here: the
Cleveland file only, a header row added, `?` written as an empty value, and the diagnosis
turned into a 0/1 target.
