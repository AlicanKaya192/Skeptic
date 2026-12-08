import numpy as np
import pytest

from skeptic.stats.bootstrap import paired_bootstrap
from skeptic.stats.multiple import holm
from skeptic.stats.power import rows_needed
from skeptic.stats.reseed import fresh_seeds, reseed

FAST = 2000


def labels_and_guesses(rows, right_share, seed):
    """Binary labels and predictions that are right on about ``right_share`` of the rows."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=rows)
    wrong = rng.random(rows) >= right_share
    return truth, np.where(wrong, 1 - truth, truth)


def test_identical_predictions_give_zero_gain_and_an_interval_around_zero():
    truth, guesses = labels_and_guesses(200, 0.8, seed=1)

    result = paired_bootstrap(truth, guesses, guesses.copy(), "accuracy", resamples=FAST)

    assert result.gain == 0
    assert result.low <= 0 <= result.high


def test_clear_improvement_on_a_large_holdout_is_not_underpowered():
    truth, baseline = labels_and_guesses(2000, 0.70, seed=2)
    candidate = np.where(np.random.default_rng(3).random(2000) < 0.5, truth, baseline)

    result = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST)

    assert result.gain > 0.1
    assert result.low > 0
    assert result.underpowered is False


def test_small_difference_on_a_thirty_row_holdout_is_underpowered():
    truth, baseline = labels_and_guesses(30, 0.7, seed=4)
    candidate = baseline.copy()
    first_wrong = int(np.flatnonzero(baseline != truth)[0])
    candidate[first_wrong] = truth[first_wrong]

    result = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST)

    assert result.gain == pytest.approx(1 / 30)
    assert result.high - result.low > result.gain
    assert result.underpowered is True


def test_gain_on_an_error_metric_is_positive_when_the_error_drops():
    truth = np.linspace(0, 10, 100)
    baseline = truth + 2.0
    candidate = truth + 0.5

    result = paired_bootstrap(truth, candidate, baseline, "rmse", resamples=FAST)

    assert result.gain == pytest.approx(1.5)
    assert result.low > 0


def test_roc_auc_bootstrap_works_on_a_small_unbalanced_holdout():
    truth = np.array([0] * 18 + [1] * 2)
    scores = np.linspace(0, 1, 20)

    result = paired_bootstrap(truth, scores, 1 - scores, "roc_auc", resamples=FAST)

    assert result.gain == pytest.approx(1.0)
    assert result.low <= result.gain <= result.high


def test_same_seed_gives_the_same_interval():
    truth, baseline = labels_and_guesses(100, 0.7, seed=5)
    candidate = labels_and_guesses(100, 0.8, seed=5)[1]

    first = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST, seed=9)
    second = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST, seed=9)

    assert (first.low, first.high, first.p_value) == (second.low, second.high, second.p_value)


def test_p_value_is_small_for_a_clear_gain_and_large_for_none():
    truth, baseline = labels_and_guesses(2000, 0.70, seed=6)
    better = np.where(np.random.default_rng(7).random(2000) < 0.5, truth, baseline)

    clear = paired_bootstrap(truth, better, baseline, "accuracy", resamples=FAST)
    none = paired_bootstrap(truth, baseline, baseline.copy(), "accuracy", resamples=FAST)

    assert clear.p_value < 0.01
    assert none.p_value == 1.0


def test_interval_uses_the_requested_level():
    truth, baseline = labels_and_guesses(300, 0.7, seed=8)
    candidate = labels_and_guesses(300, 0.75, seed=8)[1]

    wide = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST, level=0.99)
    narrow = paired_bootstrap(truth, candidate, baseline, "accuracy", resamples=FAST, level=0.8)

    assert wide.high - wide.low > narrow.high - narrow.low
    assert (wide.level, narrow.level) == (0.99, 0.8)


@pytest.mark.parametrize(
    ("p_values", "expected"),
    [
        # Sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, then 0.03 > 0.05/2 stops the procedure.
        ([0.01, 0.04, 0.03, 0.005], [True, False, False, True]),
        ([0.001, 0.002, 0.003], [True, True, True]),
        ([0.2, 0.01], [False, True]),
        ([0.06], [False]),
        ([], []),
    ],
)
def test_holm_matches_the_hand_computed_table(p_values, expected):
    assert holm(p_values, alpha=0.05) == expected


def test_holm_stops_at_the_first_failure_even_if_a_later_p_value_would_pass():
    # 0.026 > 0.05/2 fails, so 0.03 <= 0.05/1 must not be rejected either.
    assert holm([0.01, 0.026, 0.03], alpha=0.05) == [True, False, False]


def test_reseed_runs_every_seed_and_summarises_the_scores():
    seen = []

    def run(seed):
        seen.append(seed)
        return {11: 0.80, 22: 0.82, 33: 0.78}[seed]

    stats = reseed(run, [11, 22, 33])

    assert seen == [11, 22, 33]
    assert stats.scores == (0.80, 0.82, 0.78)
    assert stats.mean == pytest.approx(0.80)
    assert stats.std == pytest.approx(0.02)
    assert stats.quantile(1.0) == pytest.approx(0.82)


def test_reseed_needs_at_least_two_seeds():
    with pytest.raises(ValueError, match="at least two"):
        reseed(lambda seed: 0.5, [1])


def test_fresh_seeds_are_distinct_and_unpredictable():
    first, second = fresh_seeds(5), fresh_seeds(5)

    assert len(set(first)) == 5
    assert first != second


def test_rows_needed_grows_with_the_square_of_width_over_gain():
    # An interval twice as wide as the gain needs four times the rows to shrink to it.
    assert rows_needed(gain=0.05, width=0.10, rows=200) == 800


def test_rows_needed_takes_the_size_of_the_gain_whatever_its_sign():
    assert rows_needed(gain=-0.05, width=0.10, rows=200) == 800


def test_rows_needed_rounds_up_to_whole_rows():
    # 100 * (0.10 / 0.03) ** 2 = 1111.1
    assert rows_needed(gain=0.03, width=0.10, rows=100) == 1112


def test_rows_needed_refuses_a_zero_gain():
    with pytest.raises(ValueError, match="gain"):
        rows_needed(gain=0.0, width=0.10, rows=200)
