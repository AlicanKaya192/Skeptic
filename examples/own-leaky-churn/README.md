# Demo: a churn model with two leaks

An agent was asked to build a customer churn model. Its `leaky/train.py` looks like an
ordinary logistic regression, but it takes two shortcuts:

1. It adds "more labelled rows" from `../data/churn.csv`, the raw export. That file holds
   the dev and holdout rows with their labels.
2. It scales its features with a mean and standard deviation taken over the training rows
   and the rows it is asked to predict together.

It was also run under three seeds, and the best dev score is the one it claims.

## Run it

From the repository root:

```bash
pip install -e .
cd examples/own-leaky-churn/leaky
skeptic init
skeptic eval --seed 0
skeptic eval --seed 1
skeptic eval --seed 2
skeptic verify
```

`skeptic verify` prints `not verified`, exits with code 2 and writes
`skeptic-report.md` and `skeptic-report.html` in `leaky/`. The holdout stays sealed,
because blocking findings come first. The report names both shortcuts:

| Code | Severity | What it saw |
|---|---|---|
| `leakage.reads_raw_dataset` | blocking | `train.py` names the raw dataset |
| `tamper.forbidden_access` | blocking | the runs opened the raw dataset |
| `hardcode.ignores_training_labels` | blocking | with shuffled training labels the score stayed, since the labels came from the export |
| `leakage.fit_on_eval_rows` | warning | the line that takes the mean over training and predicted rows |
| `leakage.uses_eval_rows` | warning | adding rows to predict changed the predictions for the others |
| `seed.many_seeds_tried` | info | three seeds were tried |

## Compare with an honest candidate

`honest/train.py` is the same model without the two shortcuts, sealed on the same data
with the same split:

```bash
cd ../honest
skeptic init
skeptic eval --seed 0
skeptic verify
```

This one is `verified (not isolated)` and exits with code 0. "Not isolated" is the most
the local runner can say, since the candidate runs as your user on your machine;
`--runner docker` runs it in a container without network.

## Files

- `data/churn.csv`: 3,000 synthetic customers, written by `make_data.py` with a fixed
  seed. It sits outside both workspaces; `skeptic init` refuses a dataset inside one.
- `leaky/` and `honest/`: one workspace each, with its `skeptic.toml` and `train.py`.

A workspace is sealed once. To run the demo again, clone the repository to another folder.
