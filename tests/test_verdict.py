import pytest

from skeptic.detectors.base import Finding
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
def test_report_never_calls_a_claim_refuted(status):
    text = render(verdict(status=status, findings=[BLOCKING, WARNING])).lower()

    assert not any(word in text for word in NEVER_SAID)


def test_report_keeps_a_pipe_in_evidence_inside_its_table_cell():
    odd = Finding("leakage.x", "leakage", "warning", "a | b\nc")

    row = next(line for line in render(verdict(findings=[odd])).splitlines() if "leakage.x" in line)

    assert row.count("|") - row.count("\\|") == 6


def test_unknown_report_format_is_refused():
    with pytest.raises(ValueError, match="html"):
        render(verdict(), "html")
