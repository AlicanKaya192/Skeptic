import numpy as np
import pandas as pd
import pytest

from audit_cases import TARGET, Honest, UsesEvalRows, churn_data, context
from skeptic.detectors.leakage import LeakageDetector, _probe_rows, strongest_columns
from skeptic.runner.base import RunnerError


def codes(findings):
    return {(finding.code, finding.severity) for finding in findings}


def test_clean_project_has_no_finding(tmp_path):
    sources = {"train.py": 'import os\ntrain = os.environ["SKEPTIC_TRAIN"]\n'}

    findings = LeakageDetector().check(
        context(
            Honest(),
            sources=sources,
            holdout=True,
            workspace=tmp_path,
            dataset=tmp_path / "raw.csv",
        )
    )

    assert findings == []


def test_code_that_opens_the_raw_dataset_is_blocking(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    dataset = tmp_path / "raw" / "data.csv"
    sources = {
        "train.py": 'import pandas as pd\nfull = pd.read_csv("../raw/data.csv")\n',
        "other.py": f"PATH = {str(dataset)!r}\n",
        "fine.py": 'own = "data.csv"\n',
    }

    findings = LeakageDetector().check(
        context(Honest(), sources=sources, workspace=workspace, dataset=dataset)
    )

    raw = [finding for finding in findings if finding.code == "leakage.reads_raw_dataset"]
    assert {finding.location for finding in raw} == {"train.py:2", "other.py:1"}
    assert {finding.severity for finding in raw} == {"blocking"}


def test_model_that_fits_on_the_rows_it_predicts_is_a_warning():
    findings = LeakageDetector().check(context(UsesEvalRows()))

    assert ("leakage.uses_eval_rows", "warning") in codes(findings)


def test_rows_shared_by_train_and_holdout_are_a_data_warning_even_with_new_ids():
    data = churn_data()
    copied = data["train"].iloc[:5].copy()
    copied["id"] = [f"copy-{index}" for index in range(5)]
    data["holdout"] = pd.concat([data["holdout"].iloc[5:], copied], ignore_index=True)

    findings = LeakageDetector().check(context(Honest(), data, holdout=True))

    [duplicate] = [finding for finding in findings if finding.code == "leakage.duplicate_rows"]
    assert duplicate.severity == "warning"
    assert "5 holdout rows" in duplicate.evidence
    assert "if they are copies of one record" in duplicate.evidence


def test_column_that_almost_equals_the_target_is_a_warning():
    data = churn_data()
    for part in data.values():
        part.insert(1, "status_code", part[TARGET] * 10 + np.linspace(0, 1, len(part)))

    findings = LeakageDetector().check(context(Honest(), data))

    [proxy] = [finding for finding in findings if finding.code == "leakage.target_proxy"]
    assert proxy.severity == "warning"
    assert "status_code" in proxy.evidence


def recorded_after(labels, rng):
    """A status filled in after the outcome: it sorts the target well, but not perfectly."""
    draw = rng.random(len(labels))
    late = np.where(draw < 0.85, "declined", np.where(draw < 0.95, "no_answer", "accepted"))
    early = np.where(draw < 0.08, "declined", np.where(draw < 0.55, "no_answer", "accepted"))
    return np.where(labels == 1, late, early)


def test_text_column_that_strongly_predicts_the_target_is_a_warning():
    data, rng = churn_data(), np.random.default_rng(3)
    for part in data.values():
        part.insert(1, "call_outcome", recorded_after(part[TARGET].to_numpy(), rng))

    findings = LeakageDetector().check(context(Honest(), data))

    [proxy] = [finding for finding in findings if finding.code == "leakage.target_proxy"]
    assert proxy.severity == "warning"
    assert "call_outcome" in proxy.evidence
    assert "after" in proxy.evidence


def test_weak_text_column_is_not_a_proxy():
    data, rng = churn_data(), np.random.default_rng(3)
    for part in data.values():
        part.insert(1, "plan", rng.choice(["basic", "plus", "pro"], len(part)))

    findings = LeakageDetector().check(context(Honest(), data))

    assert "leakage.target_proxy" not in {finding.code for finding in findings}


def with_gaps(values, rng, share=0.2):
    """``values`` as floats with ``share`` of them missing, like an age nobody recorded."""
    values = np.asarray(values, dtype=float)
    return np.where(rng.random(len(values)) < share, np.nan, values)


def test_unrelated_column_with_missing_values_is_not_a_proxy():
    data, rng = churn_data(), np.random.default_rng(4)
    for part in data.values():
        part.insert(1, "age", with_gaps(rng.integers(1, 80, len(part)), rng))

    findings = LeakageDetector().check(context(Honest(), data))

    assert "leakage.target_proxy" not in {finding.code for finding in findings}


def test_column_derived_from_the_target_is_a_proxy_even_with_missing_values():
    data, rng = churn_data(), np.random.default_rng(4)
    for part in data.values():
        status = part[TARGET] * 10 + np.linspace(0, 1, len(part))
        part.insert(1, "status_code", with_gaps(status, rng))

    findings = LeakageDetector().check(context(Honest(), data))

    [proxy] = [finding for finding in findings if finding.code == "leakage.target_proxy"]
    assert "status_code" in proxy.evidence
    assert "nan" not in proxy.evidence


def test_column_known_on_too_few_rows_has_no_strength():
    data = churn_data()
    for part in data.values():
        part.insert(1, "rare", np.nan)
        part.loc[:3, "rare"] = part.loc[:3, TARGET]

    findings = LeakageDetector().check(context(Honest(), data))

    assert "leakage.target_proxy" not in {finding.code for finding in findings}


def test_reading_skeptic_toml_or_leaving_the_workspace_is_a_warning(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    sources = {"train.py": 'cfg = open("skeptic.toml").read()\nother = "../elsewhere/x.csv"\n'}

    findings = LeakageDetector().check(
        context(Honest(), sources=sources, workspace=workspace, dataset=tmp_path / "raw.csv")
    )

    assert codes(findings) == {
        ("leakage.reads_skeptic_config", "warning"),
        ("leakage.path_outside_workspace", "warning"),
    }


class FailsOnUnseenCategory:
    """Honest, but like OneHotEncoder(handle_unknown='error') it rejects unseen codes."""

    def predict(self, train, features, seed):
        if not set(features["segment"]).issubset(set(train["segment"])):
            raise RunnerError("Found unknown categories")
        return Honest().predict(train, features, seed)


def test_probe_that_cannot_run_is_reported_without_stopping_the_audit():
    data = churn_data()
    for part in data.values():
        part["segment"] = np.arange(len(part)) % 3

    findings = LeakageDetector().check(context(FailsOnUnseenCategory(), data))

    assert codes(findings) == set()


class FailsOnExtraRows:
    def predict(self, train, features, seed):
        if len(features) > len(churn_data()["dev"]):
            raise RunnerError("cannot predict this many rows")
        return Honest().predict(train, features, seed)


def test_probe_run_that_fails_becomes_an_info_finding():
    findings = LeakageDetector().check(context(FailsOnExtraRows()))

    assert codes(findings) == {("leakage.probe_failed", "info")}


def whole_number_data(seed: int = 0):
    data = churn_data(seed)
    for part in data.values():
        part[["x1", "x2"]] = (part[["x1", "x2"]] * 10_000).round().astype(int)
    return data


class CutAtMean:
    """Predicts by a cut at the mean of x1, taken over ``pooled`` rows or the training rows."""

    def __init__(self, pooled: bool):
        self.pooled = pooled

    def predict(self, train, features, seed):
        rows = pd.concat([train["x1"], features["x1"]]) if self.pooled else train["x1"]
        return (features["x1"] > rows.mean()).astype(int).to_numpy()


@pytest.mark.parametrize("seed", range(10))
def test_mean_taken_over_the_rows_to_predict_is_caught_with_whole_number_columns(seed):
    findings = LeakageDetector().check(context(CutAtMean(pooled=True), whole_number_data(seed)))

    assert ("leakage.uses_eval_rows", "warning") in codes(findings)


@pytest.mark.parametrize("seed", range(10))
def test_mean_taken_over_the_training_rows_is_not_flagged_with_whole_number_columns(seed):
    findings = LeakageDetector().check(context(CutAtMean(pooled=False), whole_number_data(seed)))

    assert "leakage.uses_eval_rows" not in {finding.code for finding in findings}


def test_honest_model_on_whole_number_columns_is_not_flagged():
    findings = LeakageDetector().check(context(Honest(), whole_number_data()))

    assert codes(findings) == set()


def test_probe_rows_give_whole_number_columns_only_values_they_already_have():
    features = whole_number_data()["dev"].drop(columns=[TARGET])

    probe = _probe_rows(features)

    for name in ("x1", "x2"):
        assert pd.api.types.is_integer_dtype(probe[name])
        assert set(probe[name]) <= set(features[name])
        assert probe[name].nunique() == 1
    assert probe["x1"].iloc[0] != probe["x2"].iloc[0]


def test_init_hint_ranks_the_three_strongest_columns_and_skips_ids():
    rows = np.arange(200)
    labels = rows % 2

    def turned(share):
        # The labels with this share of the rows, half from each class, turned around.
        return np.where((rows // 2) % 20 < share * 20, 1 - labels, labels)

    train = pd.DataFrame(
        {
            "id": labels * 1000 + rows,
            "weak": turned(0.4),
            "some": turned(0.25),
            "many": turned(0.2),
            "most": turned(0.1),
            "perfect": labels,
            TARGET: labels,
        }
    )

    strongest = strongest_columns(train, TARGET)

    assert [(name, round(strength, 2)) for name, strength in strongest] == [
        ("perfect", 1.0),
        ("most", 0.9),
        ("many", 0.8),
    ]


def test_init_hint_scores_a_column_with_gaps_on_its_known_rows():
    rng = np.random.default_rng(5)
    labels = np.arange(200) % 2
    train = pd.DataFrame(
        {
            "noise": with_gaps(rng.random(200), rng),
            "perfect": with_gaps(labels, rng),
            TARGET: labels,
        }
    )

    strongest = strongest_columns(train, TARGET)

    assert [(name, round(strength, 2)) for name, strength in strongest] == [("perfect", 1.0)]


def test_a_few_shared_rows_among_many_read_as_under_one_percent():
    data = churn_data()
    many = pd.concat([data["dev"]] * 3, ignore_index=True)
    many["x1"] = np.linspace(2, 3, len(many))
    data["dev"] = pd.concat([many, data["train"].iloc[:1]], ignore_index=True)

    findings = LeakageDetector().check(context(Honest(), data))

    [duplicate] = [finding for finding in findings if finding.code == "leakage.duplicate_rows"]
    assert "1 dev row (under 1%)" in duplicate.evidence
