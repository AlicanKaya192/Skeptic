import numpy as np
import pandas as pd

from audit_cases import TARGET, Honest, UsesEvalRows, churn_data, context
from skeptic.detectors.leakage import LeakageDetector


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


def test_column_that_almost_equals_the_target_is_a_warning():
    data = churn_data()
    for part in data.values():
        part.insert(1, "status_code", part[TARGET] * 10 + np.linspace(0, 1, len(part)))

    findings = LeakageDetector().check(context(Honest(), data))

    [proxy] = [finding for finding in findings if finding.code == "leakage.target_proxy"]
    assert proxy.severity == "warning"
    assert "status_code" in proxy.evidence
