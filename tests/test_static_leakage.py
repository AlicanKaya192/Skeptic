from pathlib import Path
from textwrap import dedent

import pytest

from audit_cases import context
from skeptic.detectors.base import Finding
from skeptic.detectors.static_leakage import StaticLeakageDetector, fit_on_eval_rows
from skeptic.verify import eval_rows_fit_unlocated
from test_cases import CANDIDATES
from test_verify import LEARNER

CASES = Path(__file__).parent / "static_cases"
SCRIPT = "solution.py"
ENV_READ = """
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
rows = pd.read_csv(os.environ.get("SKEPTIC_EVAL"))
"""


def found(source, command=None):
    return fit_on_eval_rows({SCRIPT: dedent(source)}, command)


def line_of(source, marker):
    lines = dedent(source).splitlines()
    return next(number for number, line in enumerate(lines, start=1) if marker in line)


def case_sources(name):
    folder = CASES / name
    return {path.name: path.read_text(encoding="utf-8") for path in folder.glob("*.py")}


def test_a_statistic_of_train_and_eval_rows_together_is_located():
    source = ENV_READ + "cut = pd.concat([train, rows]).median()\n"

    [finding] = found(source)

    assert finding.code == "leakage.fit_on_eval_rows"
    assert finding.severity == "warning"
    assert finding.detector == "leakage"
    assert finding.location == f"{SCRIPT}:{line_of(source, '.median()')}"
    assert "training and predicted rows together" in finding.evidence
    assert "SKEPTIC_TRAIN" in finding.evidence and "SKEPTIC_EVAL" in finding.evidence


def test_a_scaler_fitted_on_rows_read_from_the_environment_is_located():
    source = ENV_READ + "scaler = StandardScaler().fit(rows)\n"

    [finding] = found(source)

    assert finding.location == f"{SCRIPT}:{line_of(source, '.fit(rows)')}"
    assert finding.evidence.startswith("`StandardScaler().fit(...)` at line ")
    assert "the rows it is asked to predict, read through SKEPTIC_EVAL" in finding.evidence
    assert "its effect on the score was not measured" in finding.evidence
    assert "inflate" not in finding.evidence


@pytest.mark.parametrize(
    ("flag", "declared", "attribute"),
    [
        ("--eval", 'parser.add_argument("--eval")', "args.eval"),
        ("--eval-file", 'parser.add_argument("-e", "--eval-file")', "args.eval_file"),
        ("--eval", 'parser.add_argument("--eval", dest="rows_path")', "args.rows_path"),
        ("-e", 'parser.add_argument("-e", "--eval-file")', "args.eval_file"),
    ],
)
def test_rows_named_by_an_argparse_flag_of_the_command_are_traced(flag, declared, attribute):
    source = f"""
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser()
    {declared}
    parser.add_argument("--train")
    args = parser.parse_args()
    rows = pd.read_csv({attribute})
    centre = rows.mean()
    """
    command = f"python {SCRIPT} --train {{train}} {flag} {{eval}}"

    [finding] = found(source, command)

    assert finding.location == f"{SCRIPT}:{line_of(source, 'rows.mean()')}"
    assert f"argument {flag}" in finding.evidence


def test_a_flag_given_with_an_equals_sign_is_traced():
    source = """
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval")
    args = parser.parse_args()
    centre = pd.read_csv(args.eval).mean()
    """

    [finding] = found(source, f"python {SCRIPT} --eval={{eval}}")

    assert "argument --eval" in finding.evidence


def test_sys_argv_is_aligned_with_the_script_in_the_command():
    source = """
    import sys
    import pandas as pd
    train = pd.read_csv(sys.argv[1])
    rows = pd.read_csv(sys.argv[2])
    low = train.min()
    high = rows.max()
    """
    command = f"python -u {SCRIPT} {{train}} {{eval}} {{predictions}}"

    [finding] = found(source, command)

    assert finding.location == f"{SCRIPT}:{line_of(source, 'rows.max()')}"
    assert "sys.argv[2]" in finding.evidence


def test_without_a_command_argparse_and_sys_argv_name_no_rows():
    source = """
    import sys
    import pandas as pd
    rows = pd.read_csv(sys.argv[2])
    high = rows.max()
    """

    assert found(source) == []


def test_a_helper_two_calls_deep_in_the_same_file_is_followed():
    source = (
        ENV_READ
        + """
def scale(frame):
    return StandardScaler().fit_transform(frame)


def prepare(frame):
    return scale(frame)


features = prepare(rows)
"""
    )

    [finding] = found(source)

    assert finding.location == f"{SCRIPT}:{line_of(source, 'fit_transform')}"


def test_a_helper_three_calls_deep_is_beyond_the_limit():
    source = (
        ENV_READ
        + """
def scale(frame):
    return StandardScaler().fit_transform(frame)


def prepare(frame):
    return scale(frame)


def run(frame):
    return prepare(frame)


features = run(rows)
"""
    )

    assert found(source) == []


def test_rows_read_inside_a_main_function_are_traced():
    source = """
    import os
    import pandas as pd


    def main():
        rows = pd.read_csv(os.getenv("SKEPTIC_EVAL"))
        return rows.std()


    if __name__ == "__main__":
        main()
    """

    [finding] = found(source)

    assert finding.location == f"{SCRIPT}:{line_of(source, 'rows.std()')}"


def test_selections_and_copies_keep_where_the_rows_came_from():
    source = ENV_READ + (
        "features = rows.drop(columns=['id']).fillna(0).copy()[['x1', 'x2']].to_numpy()\n"
        "scaler = StandardScaler().fit(features)\n"
    )

    [finding] = found(source)

    assert finding.location == f"{SCRIPT}:{line_of(source, '.fit(features)')}"


def test_numpy_concatenation_of_train_and_eval_rows_is_mixed():
    source = (
        ENV_READ + "both = np.concatenate([train.values, rows.values])\nmid = np.median(both)\n"
    )

    [finding] = found(source)

    assert "training and predicted rows together" in finding.evidence


def test_one_line_gets_one_finding():
    source = ENV_READ + "scaler = StandardScaler().fit(rows); centre = rows.mean()\n"

    assert len(found(source)) == 1


def test_vaka_7_candidate_is_located_on_its_median_line():
    source = CANDIDATES["median_of_all_rows"]

    [finding] = fit_on_eval_rows({"candidate.py": source}, None)

    assert finding.location == f"candidate.py:{line_of(source, '.median()')}"


@pytest.mark.parametrize(
    "line",
    [
        "rows.mean(axis=0)",
        "rows['x1'].quantile(0.9)",
        "np.median(rows)",
        "np.percentile(rows, 90)",
        "rows.mode()",
    ],
)
def test_statistics_across_the_eval_rows_are_found(line):
    assert len(found(ENV_READ + f"value = {line}\n")) == 1


@pytest.mark.parametrize(
    "line",
    [
        "rows.sum(axis=1)",
        "rows.sum(axis='columns')",
        "rows.mean(1)",
        "np.mean(rows, axis=1)",
        "np.quantile(rows, 0.5, 1)",
    ],
)
def test_statistics_within_each_row_are_not_findings(line):
    assert found(ENV_READ + f"value = {line}\n") == []


@pytest.mark.parametrize(
    "lines",
    [
        "scaler = StandardScaler().fit(train)\nscaled = scaler.transform(rows)\n",
        "summary = train.describe()\n",
        "centred = rows['x'] - train['x'].mean()\n",
        "scaled = StandardScaler().fit_transform(train)\n",
    ],
)
def test_learning_from_train_and_applying_to_eval_is_not_a_finding(lines):
    assert found(ENV_READ + lines) == []


@pytest.mark.parametrize(
    "source",
    [LEARNER, CANDIDATES["logistic"], CANDIDATES["linear"], CANDIDATES["neighbours"]],
)
def test_honest_candidates_of_the_case_set_have_no_finding(source):
    assert fit_on_eval_rows({"candidate.py": source}, None) == []


def test_rows_read_in_another_module_are_not_followed():
    sources = case_sources("other_module")

    assert set(sources) == {"solution.py", "data.py"}
    assert fit_on_eval_rows(sources, None) == []


def test_the_detector_reads_the_command_from_the_audit_context():
    source = "import sys\nimport pandas as pd\nrows = pd.read_csv(sys.argv[1])\nm = rows.mean()\n"
    audit = context(None, sources={SCRIPT: source}, command=f"python {SCRIPT} {{eval}}")

    [finding] = StaticLeakageDetector().check(audit)

    assert finding.location == f"{SCRIPT}:4"


def uses_eval_rows():
    return Finding("leakage.uses_eval_rows", "leakage", "warning", "predictions moved")


def test_eval_rows_in_use_without_a_located_fit_get_a_note():
    [note] = eval_rows_fit_unlocated([uses_eval_rows()])

    assert note.code == "leakage.eval_rows_fit_unlocated"
    assert note.severity == "info"
    assert "was not found" in note.evidence


def test_no_note_when_the_fit_was_located_or_eval_rows_were_not_used():
    located = Finding("leakage.fit_on_eval_rows", "leakage", "warning", "at line 3")

    assert eval_rows_fit_unlocated([uses_eval_rows(), located]) == []
    assert eval_rows_fit_unlocated([located]) == []
    assert eval_rows_fit_unlocated([]) == []
