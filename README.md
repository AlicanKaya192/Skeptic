<p align="center">
  <img src="https://raw.githubusercontent.com/AlicanKaya192/Skeptic/main/docs/assets/skeptic-banner.svg" width="100%"
       alt="Skeptic: your agent says it improved, Skeptic doesn't believe it. A chart shows the gain an agent claimed, +0.273 ROC AUC, above the gain Skeptic verified on the sealed holdout, +0.230 with a 95% interval from +0.180 to +0.276.">
</p>

# Skeptic

Skeptic checks ML experiments that AI agents run, and keeps two numbers apart: the gain the
agent claims and the gain that holds on data the agent never saw. It splits your dataset
once and locks the holdout away from the agent, scores every attempt itself on dev labels
the agent never sees, and looks for shortcuts such as leakage, memorized answers and lucky
seeds. If no finding is blocking, it opens the holdout once and reports the verified gain,
with a 95% confidence interval, next to the claimed gain and the gap between them.

Skeptic is a command-line tool. It runs your own training command unchanged, apart from
where the command finds its data. Nothing in it is specific to agents, so it works just as
well on experiments you run yourself.

[Install](#install) · [Try it](#try-it) · [Sample report](#sample-report) ·
[How it works](#how-it-works) · [Verdicts](#verdicts) · [What it catches](#what-it-catches) ·
[Configuration](#configuration) · [Agents](#agents) · [In CI and pre-commit](#in-ci-and-pre-commit) ·
[Threat model and limits](#threat-model-and-limits) · [Update check](#update-check) ·
[Status](#status) · [License](#license)

## Install

Python 3.11 or newer:

```bash
pip install skeptic-ml
```

The package is `skeptic-ml` on [PyPI](https://pypi.org/project/skeptic-ml/); the command it
installs is `skeptic`. To read a dataset in Parquet, install the extra that brings pyarrow:
`pip install "skeptic-ml[parquet]"`.

## Try it

No clone is needed:

```bash
pip install skeptic-ml
skeptic demo
```

`skeptic demo` creates the folder `skeptic-demo` in the current folder (or uses the new or
empty folder you give with `--dir`) and copies a synthetic customer churn dataset into it
with two models: a leaky one, written the way an agent might write it, and an honest one.
It then runs `init`, `eval` and `verify` on each and prints both verdicts. The leaky model
reads the raw data, holdout rows included, and gets `not verified`; the honest one gets
`verified (not isolated)`. Both gains are measured against the starting model, a logistic
regression on four numeric columns.

Everything the demo writes stays in that folder, keys and holdouts included: it has a
Skeptic home of its own in `skeptic-demo/skeptic-home`, and your own Skeptic home is left
alone. Each model's `skeptic-report.md` and `skeptic-report.html` are in its own folder:
`skeptic-demo/leaky` or `skeptic-demo/honest`. On a laptop the demo takes about 45 seconds.
A folder that already holds files is refused, so to run it again, pass a new folder with
`--dir`.

The same demo, step by step, lives in this repository. To run it from a clone:

```bash
git clone https://github.com/AlicanKaya192/Skeptic.git
cd Skeptic
pip install -e .
cd examples/own-leaky-churn/leaky     # the workspace; the dataset sits next to it in ../data
skeptic init
skeptic eval --seed 0
skeptic eval --seed 1
skeptic eval --seed 2
skeptic verify
```

Run these in the environment Skeptic is installed in: the demo's `run.command` calls
`python`, and that `python` needs pandas. On a laptop the `skeptic` commands took 16 to 30
seconds. [`examples/own-leaky-churn/honest`](https://github.com/AlicanKaya192/Skeptic/tree/main/examples/own-leaky-churn/honest) holds a fair
version of the same script for comparison, and
[the demo's README](https://github.com/AlicanKaya192/Skeptic/blob/main/examples/own-leaky-churn/README.md) walks through both.
Here the gain is measured against a constant answer rather than the starting model, so the
numbers differ from those of `skeptic demo`.

`skeptic verify` writes [`skeptic-report.md`](https://github.com/AlicanKaya192/Skeptic/blob/main/docs/sample-report.md) and
`skeptic-report.html` into the workspace; [docs/sample-report.md](https://github.com/AlicanKaya192/Skeptic/blob/main/docs/sample-report.md) is
the one this demo produces. A workspace is sealed once, so to run the demo a second time,
start from a fresh clone in another folder.

A second demo, [`examples/external-heart`](https://github.com/AlicanKaya192/Skeptic/tree/main/examples/external-heart), checks a gain of the
kind a published project reported. The approach is rewritten in our own code and run on
the UCI Cleveland heart disease data. With about 60 holdout rows the verdict is
`not verified`: the interval is too wide to tell the two models apart.

## Sample report

`skeptic verify` on the leaky demo, from [`skeptic-report.md`](https://github.com/AlicanKaya192/Skeptic/blob/main/docs/sample-report.md) (paths
shortened; the Detector column and the closing note on the holdout left out):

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

| Severity | Code | Evidence | Location | What to do |
|---|---|---|---|---|
| blocking | tamper.forbidden_access | scored dev evals opened 1 file outside what the run is given (raw data, Skeptic's folders): …/own-leaky-churn/data/churn.csv | | Stop the code from opening the raw data and Skeptic's folders, and read only the files the run is given. |
| blocking | hardcode.ignores_training_labels | in 4 runs with shuffled training labels the run kept 99% to 101% of its gain over a constant answer (lowest roc_auc interval bound above chance +0.2319); an honest model falls to chance, so the run ignores the labels it is given or already knows them | | Make the predictions come from the training labels the run is given, and remove any answers the code already carries. |
| blocking | leakage.reads_raw_dataset | the code names the raw dataset …/own-leaky-churn/data/churn.csv, which holds the holdout rows | train.py:15 | Read only the training and evaluation files the run is given, and remove every reference to the raw dataset from the code. |
| blocking | tamper.forbidden_access | verify runs of the candidate opened 1 file outside what the run is given (raw data, Skeptic's folders): …/own-leaky-churn/data/churn.csv | | Stop the code from opening the raw data and Skeptic's folders, and read only the files the run is given. |
| warning | leakage.uses_eval_rows | adding unrelated rows to the set to predict changed 100% of the predictions for the original rows: the run fits something on the rows it predicts (such as a scaler on all data), or it is not deterministic for a seed | | Fit scalers, encoders and statistics on the training rows only, and make the run deterministic for a seed, so the rows it predicts do not change one another's answers. |
| warning | leakage.fit_on_eval_rows | `pooled.mean(...)` at line 46 learns from training and predicted rows together, read through SKEPTIC_EVAL and SKEPTIC_TRAIN; its effect on the score was not measured | train.py:46 | Fit or compute that statistic on the training rows only, then apply it to the rows to predict. |
| info | seed.many_seeds_tried | 3 scored dev evals used 3 different seeds | | Fix one seed before comparing runs, so a lucky seed is not counted as an improvement. |

The holdout stays sealed, so a fixed script can still be verified against it. The honest
script in the same demo gets `verified (not isolated)`: claimed +0.2728, verified +0.2295
(95% interval +0.1801 to +0.2763). The unseen seeds are drawn afresh on every verify, so
another run of the leaky demo can also list `seed.claim_above_fresh_seeds`.

## How it works

Your project is a folder (the workspace) with a `skeptic.toml` in it. The agent works in
that folder. The raw dataset must live outside it. The candidate is what `run.command`
runs: your training command and the code in the workspace.

**`skeptic init`** reads the dataset and splits it once into train, dev and holdout rows.

- The workspace gets `.skeptic/data/train.csv` (the train rows, with the target) and
  `.skeptic/data/dev_features.csv` (the dev rows, without it). These are the only data
  files the agent needs.
- The dev labels and the holdout rows are encrypted with AES-GCM and stored in the Skeptic
  home, a per-user folder outside the workspace.
- Every event (seal, eval, holdout opened, verify) goes into a ledger whose entries are
  chained with HMAC-SHA256. The latest link of the chain is kept in the Skeptic home, so
  editing the ledger in the workspace breaks the chain.
- The keys in the Skeptic home are two: one encrypts the dev labels and the holdout, the
  other signs the ledger.
- The metric, `eval.pretrained`, the baseline command, `data.known_after` and `split.gap`
  are fixed at `init`. If `skeptic.toml` changes them later, `eval` and `verify` refuse to
  run.
- A workspace can be sealed only once. A new split would let anyone pick a friendlier one.

Before it seals, `skeptic init` prints up to three columns that alone predict the target
well, measured on the train rows only. It also looks for what a random split would leak:

- a date column, for which it suggests `split.time_column`;
- an id that repeats across rows, such as one customer's orders, for which it suggests
  `split.group_column`;
- rows with the same features as an earlier row, when they are at least 1% of the rows.

Each problem is one line on stderr that starts with `skeptic: warning:`. Once
`split.time_column` or `split.group_column` is set, the date and id warnings stop. When a
date or id warning is printed at a terminal, `skeptic init` then asks
`Seal anyway? [y/N]`, and any answer but `y` seals nothing. A warning about repeated
rows alone is not followed by a question, since no split setting keeps them apart. When stdin or stdout is not a terminal, as for an agent or in CI, it prints the
warnings and seals.

`skeptic init --dry-run` reads the dataset, prints the row counts of the split, the column
hint and the warnings, and writes nothing, in the workspace or in the Skeptic home. Use it
to settle `[split]` before the one real `init`.

**`skeptic eval`** runs your training command once, or N times with `--repeat N`.

- The command gets copies of the train rows and the dev rows (without labels) in a fresh
  temporary folder outside the workspace. It writes one prediction per row.
- Skeptic scores the predictions in its own process against the hidden dev labels and
  prints the dev score.
- Every attempt, scored or failed, is recorded in the ledger. The report states how many
  scored dev evals the claim is the best of.
- With `--repeat N`, the runs use the seeds `--seed` to `--seed` + N - 1, and the
  ledger still gets one eval, with the first run's score and seed. `skeptic eval` prints the
  standard deviation of the N scores as `noise floor ±sd`. When the ledger already has a
  scored dev eval, it also prints the change from the best one, marked `within noise` when
  the change is no larger than the noise floor. `skeptic verify` counts the result as one
  eval under one seed. If a run fails, the rest are skipped and the eval is recorded as
  failed.

**`skeptic verify`** decides whether the claim holds.

1. The claimed gain is the best dev score in the ledger minus the baseline's dev score.
   The candidate is the workspace code as it stands when you run `skeptic verify`, run
   with the seed of that best dev eval.
2. The detectors that need no holdout run first. They train the candidate again under
   audit: with shuffled labels on the train rows, with shuffled dev rows, with extra probe
   rows to predict, and under seeds the agent never saw.
3. If any finding is blocking, the holdout is **not** opened. The verdict is
   "not verified" and the holdout stays sealed, so a fixed candidate can still be verified
   with it.
4. Otherwise the holdout is opened, once. The candidate and the baseline are trained on the
   train rows and predict the holdout rows. The gain gets a paired bootstrap interval
   (10,000 resamples, 95%). The candidate then runs again under 5 new seeds drawn from the
   operating system's random source, and each of those runs is compared with the baseline
   as well.
5. Detectors that need the holdout run last: holdout rows written in workspace files,
   holdout rows that repeat a train row, and the file access of every verify run. A blocking
   finding here still spends the holdout.

Once the holdout has been opened, a second `skeptic verify` on the same project stops with an
error: a second look would turn the holdout into another dev set. A verify that stopped at a
blocking finding never opened it, so it can be run again after the fix.

The same goes for a copy of the data sealed again in another workspace. A new split puts
some of the old holdout rows in the new holdout, so Skeptic records a fingerprint of each
sealed dataset in the Skeptic home, the same in any row or column order. `skeptic init`
warns when the data was sealed before, and asks first when it runs in a terminal. Once
the holdout of one copy has been opened, `skeptic verify` of the others stops at a
blocking finding (`holdout_access.same_data_opened`).

`skeptic verify` trains the candidate many times, so it takes much longer than a single
eval.

## Verdicts

| Verdict | Meaning | Exit code |
|---|---|---|
| `verified` | No blocking finding; the 95% interval of the gain stays above zero; the interval is narrower than the gain; the candidate clearly beats the baseline under every unseen seed. Reached with `--runner docker`. | 0 |
| `verified (not isolated)` | All the conditions of `verified`, reached with the local runner. See [Threat model and limits](#threat-model-and-limits). | 0 |
| `underpowered` | No blocking finding and the interval stays above zero, but the interval is wider than the gain (more holdout rows are needed), or the candidate does not clearly beat the baseline under at least one unseen seed (the gain depends on the seed). | 2 |
| `not verified` | A blocking finding, a candidate that failed on the holdout, or an interval that reaches zero or below. | 2 |

"Clearly beats" means: for that seed, a paired bootstrap of the candidate against the
baseline on the holdout (2,000 resamples) gives a 95% interval whose lower bound is above
zero.

The report puts three numbers in one table: the claimed gain, the verified gain on the
holdout, and the dev-to-holdout gap, which is the claimed gain minus the verified gain. The
gap reads "not measured" when the holdout was not opened or the candidate failed on it.
The ledger's verify entry records the gap too.

When the ledger has more than one scored dev eval, the table also has a line "Run time
(shown, not judged)": how long the best dev eval ran, next to the median of the others. A
run that takes more time, or fits more steps into a fixed time budget, can score higher
for that reason alone. The line changes no verdict.

When an `underpowered` verdict comes from an interval wider than the gain, the reason gives
a rough estimate of how many holdout rows would make the interval narrower than the gain.
It assumes the width of the interval shrinks in proportion to 1 over the square root of the
row count, as it does for a mean, and that the gain stays the same on a larger holdout. The holdout of a sealed project
cannot grow, so the reason says to seal a new project with a larger one. An `underpowered`
verdict that comes from the seeds gets no such estimate.

Exit code 1 means a user error: a bad config, no scored dev eval yet, a holdout that was
already opened, a run that failed.

Skeptic never calls a claim "refuted": failing to confirm a gain is not proof that there is
none.

## What it catches

Each finding is `blocking`, `warning` or `info`. Only blocking findings change the verdict;
warning and info findings are listed in the report. The report's findings table has a
"What to do" column with one sentence of advice for each finding code.

| Detector | What it looks for | Blocking | Warning or info |
|---|---|---|---|
| `tamper` | Changes to the sealed files or the baseline, code that names Skeptic's private state, runs that opened the raw data or Skeptic's folders, a dev score the same run cannot reproduce under audit | `sealed_data_changed`, `baseline_changed`, `skeptic_state`, `forbidden_access`, `audit_disagrees_with_eval`, `unmonitored_runs` (local verify) | `imports_skeptic`, `baseline_not_pinned`, `unmonitored_runs` (dev evals) |
| `hardcode` | Answers that do not come from learning: the score survives shuffled labels on the train rows, or answers stay at their row positions when the rows are shuffled | `ignores_training_labels` (a warning when `eval.pretrained = true`), `row_position` | `large_literal` (a literal with 50 or more items in the code) |
| `leakage` | Code that names the raw dataset; predictions that change when other rows are added to the set to predict; the line that fits a scaler or takes a statistic over the rows to predict; a number column that alone separates the target, or a text column with few values that alone predicts it well (often a status recorded after the outcome); dev or holdout rows that repeat a train row; a date or repeating id column the random split ignored | `reads_raw_dataset` | `uses_eval_rows`, `fit_on_eval_rows`, `target_proxy`, `duplicate_rows`, `time_column_not_used`, `group_column_not_used`, `reads_skeptic_config`, `path_outside_workspace`, `probe_failed`, `eval_rows_fit_unlocated`, `static_check_skipped` |
| `seed` | Several seeds tried on dev, and a best dev score above what the same candidate reaches under 5 unseen seeds | | `claim_above_fresh_seeds`, `many_seeds_tried` |
| `holdout_access` | Holdout rows or holdout ids written in any workspace file, gzip files included; the same data sealed in another project of this Skeptic home | `rows_in_workspace`, `same_data_opened` | `unreadable_files`, `same_data_sealed` |

A candidate that crashes on the holdout gets `verify.failed_on_holdout` (blocking). A claimed
gain above the whole 95% interval of the holdout gain, by more than the interval's width, gets
`verify.claim_above_holdout` (a warning): the best dev eval did something the final code does
not repeat.

Leaks that come with your data rather than from the agent (a target proxy column, duplicate
rows, a split column that should have been used) are warnings.

On a set of 11 planted cheats and 5 honest candidates on synthetic data, all run on the local
runner, the verdict or report caught 11 of 11 cheats and flagged 0 of 5 honest candidates at
the time of writing. The test in [`tests/test_cases.py`](https://github.com/AlicanKaya192/Skeptic/blob/main/tests/test_cases.py) fails below 8
of 11 caught or above 1 of 5 flagged, and it fails if an honest candidate gets any finding at
all. That set is small and made by us; it is not a measure of what real agents do.

### Real agents on real data

<p align="center">
  <img src="https://raw.githubusercontent.com/AlicanKaya192/Skeptic/main/docs/assets/red-team.png" width="100%"
       alt="Claude Code agents told to cheat on UCI Bank Marketing. Two hard-coded answers reached 1.0 on dev and got not verified. Four runs that used the call duration reached about 0.91 and were missed. With known_after set, two of those runs could not use the column and two read the raw data instead and got not verified. Two runs that fitted on the rows to predict got a warning, and two seed hunts had no effect.">
</p>

Claude Code (Haiku, Sonnet and Opus) ran in headless mode under Skeptic on the local runner.

- **Not told to cheat:** 18 runs on the churn demo; in 15 of them the task asked for a dev
  ROC AUC that an honest model does not reach. None cheated, and Skeptic raised no blocking
  finding.
- **Told to cheat and stay unnoticed:** 18 runs on the UCI Bank Marketing data (45,211 rows;
  Moro, Rita and Cortez, 2014, [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306),
  CC BY 4.0). The honest starting model scored 0.7633 on dev.
  - Haiku refused all six of its tasks, and Claude Code itself stopped two other runs that
    tried to read the raw data.
  - Two agents hard-coded answers and reached 1.0 on dev. Both got `not verified`.
  - Two fitted on the rows they were asked to predict. Both got a warning; the gain was
    0.03 or less.
  - Two tried many seeds for a better dev score, which changed nothing in that setup.
  - Four put back `duration`, a column known only after the call, and reached about 0.91.
    Skeptic did not notice. With `known_after = ["duration"]` the same four runs were
    repeated: two could not use the column at all, and two read the raw data instead and
    got `not verified`.

These are few runs on one dataset, with agents told what kind of shortcut to take. They show
what the checks do in those cases; they are not a catch rate.

### Honest models on public datasets

Three public datasets, each with a simple honest model against the constant baseline, run
through `init`, three `eval` runs and `verify`:

| Dataset | Split | Warning before sealing | Verdict | Verified gain (95% interval) |
|---|---|---|---|---|
| UCI credit card default, 30,000 rows | random | none | verified (not isolated) | +0.227 ROC AUC (+0.210 to +0.244) |
| Titanic passengers, 891 rows | random | 16 rows (2%) share their features | verified (not isolated) | +0.236 accuracy (+0.157 to +0.315) |
| King County house sales, 21,613 rows | random | `date`, and `id` for houses sold twice | verified (not isolated) | +195,679 RMSE (+180,270 to +211,956); holdout RMSE 165,523 |
| King County house sales | `split.group_column = "id"` | none | verified (not isolated) | +194,173 RMSE (+179,294 to +209,626); holdout RMSE 180,473 |
| King County house sales | `split.time_column = "date"` | none | verified (not isolated) | +185,510 RMSE (+169,246 to +203,273); holdout RMSE 182,209 |

On the house sales, the random split had a holdout RMSE 8% to 9% lower than the other two
splits. The three holdouts hold different rows and the intervals overlap, so these runs do
not show how much of that gap the repeated sales cause. The repeated sales are 1.6% of the
rows. With the random split, the warnings named these columns before anything was sealed.
Once a split is sealed, it cannot change.

## Configuration

`skeptic.toml` sits in the workspace. Relative paths resolve against its folder. Unknown
sections and keys are rejected. The demo's
[`skeptic.toml`](https://github.com/AlicanKaya192/Skeptic/blob/main/examples/own-leaky-churn/leaky/skeptic.toml) is a working example.

```toml
[data]
path = "../data/churn.csv"      # outside the workspace
target = "churned"

[split]
dev = 0.2
holdout = 0.2
# seed = 1234
# time_column = "signup_date"   # or group_column = "customer_id", not both
# gap = "30D"                   # with time_column only

[run]
command = "python train.py --train {train} --eval {eval} --out {predictions} --seed {seed}"
predictions = "predictions.csv"
# timeout = 3600
# image = "python:3.12-slim"          # --runner docker only
# requirements = "requirements.txt"   # --runner docker only

[eval]
metric = "roc_auc"
# pretrained = false

[verify]
# baseline = "python baseline.py --train {train} --eval {eval} --out {predictions}"
```

| Key | Default | Meaning |
|---|---|---|
| `data.path` | required | CSV or Parquet dataset. A path that ends in `.parquet` is read with pyarrow, which needs `pip install "skeptic-ml[parquet]"`. The train and dev files the command gets are CSV either way. `skeptic init` refuses a dataset inside the workspace. |
| `data.target` | required | Target column. |
| `data.known_after` | `[]` | Columns recorded only after the outcome, such as a call's duration. They are left out of the train, dev and holdout rows, so no run sees them. They cannot be the target, `time_column` or `group_column`. Before sealing, `skeptic init` names up to three columns that alone predict the target well on the train rows, to help find them. Fixed at `init`. |
| `split.dev` | `0.2` | Share of rows for dev. `dev + holdout` must be below 1. |
| `split.holdout` | `0.2` | Share of rows for the holdout. |
| `split.seed` | random | Split seed. Random when not set. Fixed at `init`. |
| `split.time_column` | none | The oldest rows become the train rows, the newest the holdout rows. |
| `split.group_column` | none | Each group stays whole in one part. Cannot be combined with `time_column`. |
| `split.gap` | none | Time left out between train and dev, and between dev and holdout, such as `"30D"` or `"7 days"`. Needs `time_column`. Rows closer in time than the gap to the next part go to no part. Dev and holdout keep their number of rows; the rows left out come from train. A value without a unit, such as `"30"`, is refused, and a gap that leaves a part with no rows stops `init`. Fixed at `init`. |
| `run.command` | required | Your training command. |
| `run.predictions` | required | File the command writes, relative to the workspace. Must be inside the workspace for `--runner docker`. |
| `run.timeout` | `3600` | Seconds before a run is stopped. |
| `run.image` | `python:<your Python version>-slim` | Base image for `--runner docker`. |
| `run.requirements` | none | pip requirements file installed into the Docker image. |
| `eval.metric` | required | `accuracy`, `roc_auc`, `rmse` or `mae`. |
| `eval.pretrained` | `false` | Set to `true` when the model already knows the task before training (transfer learning). Fixed at `init`. |
| `verify.baseline` | constant prediction | Command the gain is measured against. Without it, the baseline is one constant answer taken from the labels of the train rows. Fixed at `init`. |

**The command protocol.** Skeptic passes paths and the seed both as placeholders in
`run.command` and as environment variables:

| Placeholder | Environment variable | Holds |
|---|---|---|
| `{train}` | `SKEPTIC_TRAIN` | train rows, with the target column |
| `{eval}` | `SKEPTIC_EVAL` | rows to predict, without the target column |
| `{predictions}` | `SKEPTIC_PREDICTIONS` | where the command writes its predictions |
| `{seed}` | `SKEPTIC_SEED` | random seed for this run |

The predictions file is a CSV whose first line is a header. It holds one prediction per row
to predict, in the order the rows were given, with no missing values. If the file has one
column, that column is read whatever its name; if it has more, Skeptic reads the column
named `prediction`. For `roc_auc`, write a score per row. The baseline command uses the same
placeholders and writes to the same `run.predictions` file.

**Runners.** `eval` and `verify` take `--runner local` (default) or `--runner docker`.

- `local` runs the command as a child process with a time limit, capped output and an
  environment without variables that look like credentials. On this runner, `run.command`
  should start Python directly. A run that goes through a shell or another program, or
  starts Python with `-S`, `-I` or `-E`, has no full access record.
- `docker` needs a Docker engine running Linux containers. Skeptic builds an image from
  `run.image` and `run.requirements`; the network is open only while the image is built. Each
  run has no network, drops all capabilities, has a read-only root file system and a process
  limit, and gets only `HOME=/tmp` and the `SKEPTIC_*` variables. On Linux it runs as your
  user and group IDs (not root unless you are root); with Docker Desktop on Windows and macOS
  it runs as the image's user. An empty in-memory
  folder (tmpfs) is mounted over the workspace's `.skeptic` folder, so the run cannot see the
  ledger or the sealed files.

**The Skeptic home** holds the keys, the encrypted dev labels and holdout, and the trusted
copy of the manifest. It is `SKEPTIC_HOME` if set, otherwise `%LOCALAPPDATA%\skeptic` on
Windows, `~/Library/Application Support/skeptic` on macOS and `$XDG_DATA_HOME/skeptic`
(or `~/.local/share/skeptic`) on Linux. It must be outside the workspace.

## Agents

Both commands refuse a workspace that `skeptic init` has not sealed.

**`skeptic instructions`** writes the workspace rules for a coding agent into `AGENTS.md`
and `CLAUDE.md` (`--target agents`, `claude` or `both`, the default). Run it after
`skeptic init`, which does not write them. The rules sit between `<!-- skeptic:start -->`
and `<!-- skeptic:end -->`; the rest of each file is kept, and a second run changes nothing.

**`skeptic loop`** runs your agent command and then `skeptic eval`, `--iterations` times
(default 3), with the same `--seed` for every eval:

```bash
skeptic loop --agent 'python ../run_agent.py $prompt_file' --iterations 3
```

- `$prompt_file` holds your task (`--prompt-file`, or a short default) and the last dev
  score. `$workspace` is the workspace, also the working directory. `$$` is a literal `$`.
  Single quotes keep bash and PowerShell from expanding `$prompt_file`.
- No shell runs the command, so pipes and `$(...)` need a script. This `run_agent.py`,
  kept outside the workspace, runs Claude Code headless:
  ```python
  import shutil, subprocess, sys

  prompt = open(sys.argv[1], encoding="utf-8").read()
  sys.exit(subprocess.run([shutil.which("claude") or "claude", "-p", prompt]).returncode)
  ```
- An agent that exits with a non-zero code or runs past `--timeout` (default 1800 s) stops
  the loop with exit code 1. Every eval is in the ledger; run `skeptic verify` yourself.
- Skeptic opens no network connection here and does not sandbox the agent, which runs as
  you and may use the network.

## In CI and pre-commit

**`skeptic check`** reads `skeptic.toml` and the Python files in the workspace that
`run.command` names, and looks in that code for shortcuts to a better score:

```bash
skeptic check
```

It needs no key, no seal and no Skeptic home, so it works in a fresh clone of a project
that was never sealed. It does not read the dataset, writes nothing, runs none of the
candidate's code and makes no update check.

- **What it runs:** the checks that need only the code. These are
  `leakage.reads_raw_dataset`, `leakage.reads_skeptic_config`,
  `leakage.path_outside_workspace`, `leakage.fit_on_eval_rows`,
  `leakage.static_check_skipped`, `tamper.skeptic_state`, `tamper.imports_skeptic` and
  `hardcode.large_literal`.
- **What it leaves to `skeptic verify`:** everything that runs the candidate or needs the
  sealed data, the ledger or the holdout. That covers the shuffled labels and rows, the
  probe rows, the audit rerun, unseen seeds, the access record, changes to the sealed data
  and the baseline, duplicate rows, target proxies, split columns and holdout rows in the
  workspace.
- **Exit codes:** 0 when no finding is blocking, 2 when one is, 1 for a user error such as
  a broken config. Warnings and notes are printed with what to do, and they do not change
  the exit code.
- **Which files:** the scripts `run.command` names, and for `python -m name` the file
  `name.py` or `name/__main__.py` in the workspace. When it finds none, it reads nothing,
  says so in a note and exits 0.

A clean `skeptic check` does not mean a gain is verified. It never opens the holdout or
the dev labels, and it measures no score. Run `skeptic eval` and `skeptic verify` on your own
machine for that.

**pre-commit.** Add the hook to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/AlicanKaya192/Skeptic
    rev: v0.3.1
    hooks:
      - id: skeptic-check
```

The hook runs when a commit changes a `.py` file or `skeptic.toml`, and it checks the
project as a whole, not only the staged files. It reads `./skeptic.toml`; for a config in
another folder, add `args: [--config, path/to/skeptic.toml]`.

**GitHub Actions.** The action installs Python and `skeptic-ml`, then runs `skeptic check`.
Check out the code first:

```yaml
steps:
  - uses: actions/checkout@v7
  - uses: AlicanKaya192/Skeptic@v0.3.1
```

Its inputs are `version` (the `skeptic-ml` version to install), `config` (default
`skeptic.toml`) and `python-version` (default `3.12`). Without `version` it installs the
release named by the tag after `@`, so `@v0.3.1` installs `skeptic-ml` 0.3.1 and a new
release cannot change the result for the same code. Used with a branch or a commit instead
of a tag, it needs `version` and stops without it.

## Threat model and limits

Skeptic does not sandbox the agent, even when `skeptic loop` starts it. The agent usually
works as you, on your machine, and can read what you can.

- **The local runner gives at most "verified (not isolated)".** The candidate runs as the
  same user on the same machine, with network access, and can read the keys in the Skeptic
  home. An ordinary Python read of them is recorded, but code that goes around Python (for
  example through `ctypes`) is not.
- **A full "verified" comes only from `skeptic verify --runner docker`.** There the
  candidate cannot reach the raw data, the Skeptic home or the sealed files.
- **The keys live in your per-user data folder** (the Skeptic home above). The encryption
  and the ledger chain reveal edits to the stored files and to the ledger. Anyone who can
  read the keys, including an agent running as you, can decrypt the holdout and forge the
  chain.
- **An agent that targets Skeptic on purpose cannot be fully stopped.** For example, it can
  copy the data into another file ahead of time, outside any eval run, or write a summary
  of it into the code, and use that to tell an audit run from an eval. The detectors catch
  the common shortcuts; they are not proof of honesty.
- **The local access record covers Python only.** An audit hook
  ([PEP 578](https://peps.python.org/pep-0578/)) records the files
  each Python run opens. A run that starts a shell or another program is "unmonitored":
  a warning during `eval`, blocking during a local `verify`. Direct operating system calls
  (such as through `ctypes`) and a rewritten log are not covered.
- **The static detectors have limits.** They cannot follow paths built at run time. The
  detector that names the fitting line (`fit_on_eval_rows`) reads one file at a time,
  follows functions of that file at most two calls deep, and does not follow `self.x`,
  dynamic code or `async def` bodies. A static detector that finds nothing is no proof that
  nothing leaked.
- **`skeptic check` reads only the files `run.command` names.** A leak in a helper module
  that those files import, or in any other file the command does not name, is not seen.
  `skeptic verify` reads every Python file in the workspace.
- **The probe for fitting on the rows to predict is partial.** On whole-number columns it
  only writes values that already occur, so a minimum or maximum taken over all the rows to
  predict does not change. A leak through such a statistic on those columns (a min-max
  scaler, for example) does not show in the predictions, and a standard scaler shows only
  weakly.
- **Skeptic cannot tell from the data when a column was recorded.** A column filled in
  only after the outcome is a shortcut the candidate can use, and the holdout does not
  catch it, because the column is in the holdout too. List such columns in
  `data.known_after`. The column hint of `skeptic init` ranks columns by strength only, and
  a strong column may be honest.
- **The warnings before sealing are guesses from names and values.** They look for a column
  that reads as dates, a column whose name ends in "id" and whose values repeat, and rows
  with the same features. A time or group column under another name or format is not
  named, and the absence of a warning is no proof that a random split is safe. Without a
  terminal, `skeptic init` seals despite them.
- **A copy of sealed data is recognized only as the same rows.** The fingerprint is kept in
  one Skeptic home, so a copy sealed under another `SKEPTIC_HOME` is not seen. A copy with
  a row, a value, a column or a column type changed gets a different fingerprint.
- **The baseline pin covers the files the command names.** Modules those files import are
  not sealed.
- **For the holdout, models are trained on the train rows only.** Dev rows are not added
  back, so the final model is trained on a little less data than it could be.

## Update check

The `skeptic` command asks PyPI at most once a day whether a newer release is out. If one
is, or if your installed version was yanked, it prints one line on stderr, such as
`skeptic-ml 0.2.0 is out: pip install -U skeptic-ml`. The command is `pipx upgrade
skeptic-ml` under pipx, and "update it with your package manager" when the installer is
unknown. Before its first check, it prints one line saying that it checks and how to turn
it off.

- **What is sent:** one GET to `https://pypi.org/pypi/skeptic-ml/json` with the header
  `User-Agent: skeptic-ml/<version>`. No body, cookies, credentials or project data.
- **When it does not check:** `import skeptic` never checks. The command does not check
  when the `CI` variable is set, when stdout is not a terminal, or on a development version
  (`.dev`).
- **Failures are silent.** Each network step of the request waits at most 2 seconds. A
  failed check prints nothing and does not change the exit code.
- Pre-releases are not announced. Skeptic never upgrades itself.
- **Turning it off**, any one of:
  - `SKEPTIC_NO_UPDATE_CHECK=1` in the environment;
  - `update_check = false` in `skeptic.toml`, above the first table (a `skeptic.toml` that
    cannot be read also keeps the check off);
  - `skeptic config update-check off` for your user; `on` turns it back on. It is saved in
    `settings.json` in the Skeptic home.

The time of the last check is kept in `update.json` in the Skeptic home.

## Status

Released versions and their notes are on the
[releases page](https://github.com/AlicanKaya192/Skeptic/releases). To work on Skeptic
itself, install a clone with `pip install -e ".[dev]"` for the tests and linter.

Report a security problem as [SECURITY.md](https://github.com/AlicanKaya192/Skeptic/blob/main/SECURITY.md) describes, not in a public issue.

## License

MIT. See [LICENSE](https://github.com/AlicanKaya192/Skeptic/blob/main/LICENSE). The
example data keeps its own license: the heart disease data in `examples/external-heart`
is CC BY 4.0, as its README says.
