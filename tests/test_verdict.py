import html

import pytest

from skeptic.detectors.base import Finding
from skeptic.detectors.fixes import FIXES
from skeptic.report import render
from skeptic.stats.bootstrap import GainInterval
from skeptic.verdict import NOT_VERIFIED, UNDERPOWERED, VERIFIED, Verdict, judge

BLOCKING = Finding("hardcode.knows_answers", "hardcode", "blocking", "kept its score", "m.py:3")
WARNING = Finding("leakage.duplicate_rows", "leakage", "warning", "3 dev rows repeat")
NEVER_SAID = ("refuted", "disproved", "debunked", "false claim", "çürütüldü")


def interval(gain, low, high):
    return GainInterval("accuracy", gain, low, high, 0.95, 10_000, 0.001)


def test_a_blocking_finding_means_not_verified_whatever_the_interval():
    status, reason = judge([BLOCKING], interval(0.3, 0.2, 0.4))

    assert status == NOT_VERIFIED
    assert "1 blocking finding" in reason


def test_no_holdout_score_means_not_verified():
    assert judge([], None)[0] == NOT_VERIFIED


@pytest.mark.parametrize("low", [0.0, -0.05])
def test_an_interval_that_reaches_zero_means_not_verified(low):
    status, reason = judge([WARNING], interval(0.1, low, 0.2))

    assert status == NOT_VERIFIED
    assert "zero" in reason


def test_an_interval_wider_than_the_gain_means_underpowered():
    assert judge([], interval(0.1, 0.01, 0.25))[0] == UNDERPOWERED


def test_a_gain_not_clearly_above_zero_under_some_unseen_seed_is_underpowered():
    # Lower interval bounds of the gain under each unseen seed.
    status, reason = judge([], interval(0.3, 0.2, 0.4), seed_lows=(0.2, -0.01, 0.1))

    assert status == UNDERPOWERED
    assert "1 of 3 unseen seeds" in reason


def test_a_gain_clearly_above_zero_under_every_unseen_seed_is_verified():
    assert judge([], interval(0.3, 0.2, 0.4), seed_lows=(0.2, 0.25, 0.1))[0] == VERIFIED


def test_a_clear_gain_without_blocking_findings_is_verified():
    assert judge([WARNING], interval(0.3, 0.2, 0.4))[0] == VERIFIED


def verdict(status=VERIFIED, isolated=True, findings=(), opened=True, **extra):
    values = {
        "status": status,
        "reason": "the gain is clear",
        "isolated": isolated,
        "runner": "docker" if isolated else "local",
        "metric": "accuracy",
        "baseline": "constant prediction (chance)",
        "dev_evals": 3,
        "best_dev_score": 0.86,
        "baseline_dev_score": 0.5,
        "claimed_gain": 0.36,
        "holdout_opened": opened,
        "interval": interval(0.31, 0.2, 0.42) if opened else None,
        "holdout_score": 0.81 if opened else None,
        "baseline_holdout_score": 0.5 if opened else None,
        "seed_scores": (0.8, 0.81, 0.82) if opened else (),
        "findings": tuple(findings),
    }
    return Verdict(**{**values, **extra})


def test_label_says_a_local_verdict_was_not_isolated():
    assert verdict(isolated=False).label == "verified (not isolated)"
    assert verdict(isolated=True).label == "verified"
    assert verdict(status=NOT_VERIFIED, isolated=False).label == "not verified"


def test_report_shows_claim_next_to_the_verified_gain():
    text = render(verdict(isolated=False))

    assert "**Verdict: verified (not isolated)**" in text
    assert "+0.3600" in text  # claimed, best of 3 dev evals
    assert "+0.3100" in text  # measured on the holdout
    assert "+0.2000 to +0.4200" in text
    assert "0 blocking" in text


def test_report_lists_findings_with_their_location():
    text = render(verdict(status=NOT_VERIFIED, findings=[BLOCKING], opened=False))

    assert "hardcode.knows_answers" in text
    assert "m.py:3" in text
    assert "not opened" in text


@pytest.mark.parametrize("status", [VERIFIED, NOT_VERIFIED, UNDERPOWERED])
@pytest.mark.parametrize("fmt", ["markdown", "html"])
def test_report_never_calls_a_claim_refuted(status, fmt):
    text = render(verdict(status=status, findings=[BLOCKING, WARNING]), fmt).lower()

    assert not any(word in text for word in NEVER_SAID)


def test_report_keeps_a_pipe_in_evidence_inside_its_table_cell():
    odd = Finding("leakage.x", "leakage", "warning", "a | b\nc")

    row = next(line for line in render(verdict(findings=[odd])).splitlines() if "leakage.x" in line)

    assert row.count("|") - row.count("\\|") == 7


def finding_row(text, code):
    return next(line for line in text.splitlines() if code in line and line.startswith("| "))


def test_findings_table_ends_with_a_what_to_do_column_and_keeps_code_third():
    text = render(verdict(findings=[BLOCKING]))

    header = next(line for line in text.splitlines() if line.startswith("| Severity"))
    assert header == "| Severity | Detector | Code | Evidence | Location | What to do |"
    assert finding_row(text, BLOCKING.code).split(" | ")[2] == BLOCKING.code


@pytest.mark.parametrize("fmt", ["markdown", "html"])
def test_report_shows_the_advice_for_a_known_code(fmt):
    leak = Finding("leakage.reads_raw_dataset", "leakage", "blocking", "reads data", "m.py:3")

    text = render(verdict(findings=[leak], opened=False), fmt)

    assert html.escape(FIXES[leak.code]) in text


def test_report_leaves_what_to_do_empty_when_there_is_no_advice():
    unmonitored = Finding("tamper.unmonitored_runs", "tamper", "warning", "2 runs unrecorded")

    row = finding_row(render(verdict(findings=[unmonitored])), unmonitored.code)

    assert unmonitored.code not in FIXES
    assert row.endswith("|  |  |")


def test_advice_is_escaped_like_the_rest_of_the_row(monkeypatch):
    monkeypatch.setitem(FIXES, "leakage.x", "use <b>one</b> | or two")
    odd = Finding("leakage.x", "leakage", "warning", "evidence")

    row = finding_row(render(verdict(findings=[odd])), "leakage.x")
    page = render(verdict(findings=[odd]), "html")

    assert row.count("|") - row.count("\\|") == 7
    assert "<b>" not in page
    assert "use &lt;b&gt;one&lt;/b&gt; | or two" in page


def test_hiding_private_folders_leaves_the_advice_as_written(tmp_path):
    leak = Finding("leakage.reads_raw_dataset", "leakage", "blocking", "reads data")

    text = render(verdict(findings=[leak], opened=False), paths={tmp_path: "~"})

    assert FIXES[leak.code] in text


def test_unknown_report_format_is_refused():
    with pytest.raises(ValueError, match="pdf"):
        render(verdict(), "pdf")


def test_report_replaces_private_folders_with_short_names(tmp_path):
    home = tmp_path / "Someone"
    leak = Finding("leakage.reads_raw_dataset", "leakage", "blocking", f"reads {home / 'raw.csv'}")
    shared = verdict(
        findings=[leak], baseline=f'"{home / "venv" / "python.exe"}" baseline.py', opened=False
    )

    for fmt in ("markdown", "html"):
        text = render(shared, fmt, paths={home: "~"})
        assert "Someone" not in text
        assert "raw.csv" in text


def test_html_report_escapes_what_the_candidate_wrote():
    odd = Finding("leakage.x", "leakage", "warning", "<script>alert(1)</script>", "<b>.py:1")

    text = render(verdict(findings=[odd]), "html")

    assert "<script>" not in text
    assert "&lt;script&gt;" in text
    assert "<b>" not in text


def test_html_report_shows_the_verdict_and_the_gain():
    text = render(verdict(isolated=False), "html")

    assert text.startswith("<!DOCTYPE html>")
    assert "verified (not isolated)" in text
    assert "+0.2000 to +0.4200" in text


def test_report_shows_the_holdout_scores_under_unseen_seeds():
    assert "0.8000 to 0.8200" in render(verdict())


def test_summary_counts_read_as_english_for_one_of_each():
    single = [
        Finding(code=code, detector=code.split(".")[0], severity=severity, evidence="x")
        for code, severity in [
            ("tamper.skeptic_state", "blocking"),
            ("leakage.uses_eval_rows", "warning"),
            ("seed.many_seeds_tried", "info"),
        ]
    ]

    text = render(verdict(status=NOT_VERIFIED, findings=single, dev_evals=1))

    assert "1 blocking, 1 warning, 1 note" in text
    assert "best of 1 dev eval," in text
    assert "1 notes" not in text and "1 warnings" not in text


def test_an_interval_too_wide_for_the_gain_says_how_many_holdout_rows_would_do():
    # 200 * (0.10 / 0.05) ** 2
    status, reason = judge([], interval(0.05, 0.01, 0.11), holdout_rows=200)

    assert status == UNDERPOWERED
    assert "about 800 holdout rows" in reason
    assert "rough estimate" in reason
    assert "seal a new project" in reason


def test_a_gain_that_depends_on_the_seed_gets_no_row_estimate():
    status, reason = judge([], interval(0.3, 0.2, 0.4), seed_lows=(-0.01,), holdout_rows=200)

    assert status == UNDERPOWERED
    assert "holdout rows" not in reason


def test_verdict_keeps_the_rows_needed_when_the_interval_was_too_wide():
    wide = verdict(status=UNDERPOWERED, interval=interval(0.05, 0.01, 0.11), holdout_rows=200)

    assert wide.rows_needed == 800


def test_verdict_has_no_rows_needed_when_the_seed_made_it_underpowered():
    assert verdict(status=UNDERPOWERED, holdout_rows=200).rows_needed is None


def test_verdict_made_without_holdout_rows_still_works():
    assert verdict().holdout_rows is None
    assert verdict(status=UNDERPOWERED, interval=interval(0.05, 0.01, 0.11)).rows_needed is None


def gap_row(text):
    return next(line for line in text.splitlines() if "Dev-to-holdout gap" in line)


def test_report_shows_the_gap_between_the_claim_and_the_verified_gain():
    # Claimed +0.36 on dev, verified +0.31 on the holdout.
    assert "+0.0500" in gap_row(render(verdict()))


def test_html_report_shows_the_gap_too():
    text = render(verdict(), "html")

    assert "Dev-to-holdout gap" in text
    assert "+0.0500" in text


@pytest.mark.parametrize("opened", [False, True])
def test_gap_is_not_measured_without_a_holdout_gain(opened):
    # Opened but failed on the holdout, or never opened: no verified gain to compare with.
    unmeasured = verdict(status=NOT_VERIFIED, opened=opened, interval=None)

    assert unmeasured.gap is None
    assert "not measured" in gap_row(render(unmeasured))


@pytest.mark.parametrize("fmt", ["markdown", "html"])
def test_report_shows_the_run_time_of_the_best_eval_next_to_the_others(fmt):
    text = render(verdict(best_eval_s=12.0, other_eval_s=(9.0, 10.0, 30.0)), fmt)

    row = next(line for line in text.splitlines() if "Run time" in line)
    assert "12.0 s" in row
    assert "10.0 s" in row  # median of the other three
    assert "3 scored dev evals" in row


@pytest.mark.parametrize(
    "times", [{}, {"best_eval_s": 12.0}, {"other_eval_s": (9.0,)}], ids=["none", "best", "others"]
)
def test_report_has_no_run_time_line_without_both_times(times):
    assert "Run time" not in render(verdict(**times))
