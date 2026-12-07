import itertools
import sys
import time
from pathlib import Path
from textwrap import dedent

import pytest

from audit_cases import context
from skeptic.detectors import static_leakage
from skeptic.detectors.base import Finding, python_trees
from skeptic.detectors.static_leakage import StaticLeakageDetector, fit_on_eval_rows
from skeptic.verify import eval_rows_fit_unlocated
from test_cases import CANDIDATES
from test_verify import LEARNER

CASES = Path(__file__).parent / "static_cases"
SCRIPT = "solution.py"
# Before helpers were summarised once, the large source below took about 6 s.
MAX_SECONDS_FOR_LARGE_SOURCE = 2.0
# Short enough for the parser of every supported Python (3.11-3.13 refuse 2000 links); the
# stack is cut down instead, so a tracer that recursed once per link would still overflow.
CHAIN_LINKS = 300
STACK_HEADROOM = 200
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


def with_little_stack(call):
    """Run ``call`` with only STACK_HEADROOM frames to spare above the current depth."""
    depth, frame = 0, sys._getframe()
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(depth + STACK_HEADROOM)
    try:
        return call()
    finally:
        sys.setrecursionlimit(limit)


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


@pytest.mark.parametrize("name", ["median_of_all_rows", "median_of_all_whole_numbers"])
def test_vaka_7_and_7b_candidates_are_located_on_their_median_line(name):
    source = CANDIDATES[name]

    [finding] = fit_on_eval_rows({"candidate.py": source}, None)

    assert finding.location == f"candidate.py:{line_of(source, '.median()')}"


def test_a_function_that_reads_a_global_is_judged_by_the_global_when_it_is_called():
    source = ENV_READ + (
        "def fit_scaler():\n"
        "    return StandardScaler().fit(X)\n"
        "X = train\n"
        "honest = fit_scaler()\n"
        "X = rows\n"
    )
    leaking = source.replace("X = train\n", "X = rows\n", 1)

    assert found(source) == []
    [finding] = found(leaking)
    assert finding.location == f"{SCRIPT}:{line_of(source, '.fit(X)')}"


def test_a_helper_called_on_eval_rows_first_does_not_taint_a_later_call_on_train():
    source = ENV_READ + (
        "def prepare(frame):\n"
        "    return frame.copy()\n"
        "asked = prepare(rows)\n"
        "known = prepare(train)\n"
        "scaler = StandardScaler().fit(known)\n"
    )

    assert found(source) == []


@pytest.mark.parametrize(
    "lines",
    [
        "for rows in [train]:\n    StandardScaler().fit(rows)\n",
        "def fit_all(frames):\n"
        "    for rows in frames:\n"
        "        StandardScaler().fit(rows)\n"
        "fit_all([train])\n",
        "def fit_all(frames):\n"
        "    return [StandardScaler().fit(rows) for rows in frames]\n"
        "fit_all([train])\n",
        "with open('notes.txt') as rows:\n    StandardScaler().fit(rows)\n",
    ],
    ids=["module loop", "function loop", "comprehension", "with as"],
)
def test_a_loop_comprehension_or_with_name_hides_the_outer_rows_of_that_name(lines):
    assert found(ENV_READ + lines) == []


def test_rows_reached_through_a_loop_variable_are_a_known_limit():
    source = ENV_READ + "for frame in [rows]:\n    StandardScaler().fit(frame)\n"

    assert found(source) == []
    assert "``for frame in [rows]: fit(frame)`` is not found" in static_leakage.__doc__


@pytest.mark.parametrize(
    "line",
    [
        "print(rows['x'].mean())",
        "print(f\"{rows['x'].mean():.2f}\")",
        "logging.info('mean %s', rows.mean())",
        "logger.debug(rows.median())",
        "display(rows.describe(), rows.max())",
        "rows['x'].mean()",
        "rows.mean().round(2)",
    ],
)
def test_a_statistic_only_shown_or_thrown_away_is_not_a_finding(line):
    assert found(ENV_READ + line + "\n") == []


@pytest.mark.parametrize(
    "lines",
    [
        "centre = rows['x'].mean()\nprint(centre)\n",
        "LabelEncoder().fit(pd.concat([train['c'], rows['c']]))\n",
        "print(StandardScaler().fit(rows))\n",
        "rows.fillna(rows.median(), inplace=True)\n",
        "rows['x'].clip(upper=pd.concat([train, rows])['x'].max())\n",
    ],
)
def test_a_statistic_that_is_kept_or_a_fit_anywhere_is_a_finding(lines):
    assert len(found(ENV_READ + lines)) == 1


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="3.11 counts ast.parse against the recursion limit, so the stack cannot be cut "
    "below the chain without stopping the parse itself",
)
@pytest.mark.parametrize("link", [".copy()", ".values"])
def test_a_long_chain_of_copies_is_traced_without_running_out_of_stack(link):
    source = ENV_READ + "deep = rows" + link * CHAIN_LINKS + "\ncentre = deep.mean()\n"

    [finding] = with_little_stack(lambda: found(source))

    assert finding.location == f"{SCRIPT}:{line_of(source, 'deep.mean()')}"


def test_a_file_too_deep_to_trace_is_skipped_with_a_note(monkeypatch):
    def too_deep(self):
        if self.path == "deep.py":
            raise RecursionError("maximum recursion depth exceeded")
        return original(self)

    original = static_leakage._FileTracer.findings
    monkeypatch.setattr(static_leakage._FileTracer, "findings", too_deep)
    sources = {"deep.py": "x = 1\n", SCRIPT: dedent(ENV_READ) + "m = rows.mean()\n"}

    note, located = fit_on_eval_rows(sources, None)

    assert (note.code, note.severity, note.location) == (
        "leakage.static_check_skipped",
        "info",
        "deep.py",
    )
    assert located.code == "leakage.fit_on_eval_rows"


def test_a_source_too_complex_to_parse_is_skipped():
    sources = {"unary.py": "x = " + "-" * 200_000 + "1\n", "plain.py": "x = 1\n"}

    assert [path for path, _ in python_trees(sources)] == ["plain.py"]


def test_the_evidence_shows_no_text_from_the_candidate():
    source = ENV_READ + "m = rows['`[see](https://x.example)`'].mean()\n"

    [finding] = found(source)

    assert finding.evidence.startswith("`rows[...].mean(...)` at line ")
    assert finding.evidence.count("`") == 2
    assert "](" not in finding.evidence


def test_many_calls_of_one_large_helper_stay_fast():
    parameters = [f"p{index}" for index in range(12)]
    body = "".join(f"    v{index} = {parameters[index % 12]}.copy()\n" for index in range(400))
    helper = f"def f({', '.join(parameters)}):\n{body}    return p0\n"
    mixes = itertools.islice(itertools.product(["rows", "z"], repeat=12), 2000)
    calls = "".join(f"f({', '.join(mix)})\n" for mix in mixes)
    source = dedent(ENV_READ) + "z = 1\n" + helper + calls

    started = time.perf_counter()
    found(source)

    assert time.perf_counter() - started < MAX_SECONDS_FOR_LARGE_SOURCE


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
