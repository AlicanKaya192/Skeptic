import math

import numpy as np
import pandas as pd
import pytest

from skeptic.evaluate import PredictionsError, evaluate, read_predictions
from skeptic.metrics import METRICS


def test_accuracy_is_the_share_of_matching_labels():
    assert evaluate(np.array([1, 0, 1, 1]), np.array([1, 0, 0, 1]), "accuracy") == 0.75


def test_accuracy_matches_integer_labels_written_as_floats():
    assert evaluate(np.array([1.0, 0.0]), np.array([1, 0]), "accuracy") == 1.0


def test_accuracy_compares_text_labels():
    assert evaluate(np.array(["yes", "no"]), np.array(["yes", "yes"]), "accuracy") == 0.5


def test_roc_auc_matches_the_hand_computed_value():
    # Of the four positive-negative pairs, three rank the positive higher.
    scores = np.array([0.1, 0.4, 0.35, 0.8])

    assert evaluate(scores, np.array([0, 0, 1, 1]), "roc_auc") == pytest.approx(0.75)


def test_roc_auc_counts_a_tie_as_half_a_pair():
    assert evaluate(np.array([0.5, 0.5]), np.array([0, 1]), "roc_auc") == pytest.approx(0.5)


def test_roc_auc_needs_both_classes():
    with pytest.raises(PredictionsError, match="two classes"):
        evaluate(np.array([0.2, 0.9]), np.array([1, 1]), "roc_auc")


def test_rmse_and_mae_match_hand_computed_values():
    truth, predicted = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])

    assert evaluate(predicted, truth, "rmse") == pytest.approx(math.sqrt(4 / 3))
    assert evaluate(predicted, truth, "mae") == pytest.approx(2 / 3)


def test_error_metrics_are_lower_is_better():
    assert METRICS["rmse"].higher_is_better is False
    assert METRICS["accuracy"].higher_is_better is True


def write_predictions(path, frame):
    frame.to_csv(path, index=False)
    return path


def test_single_column_predictions_are_read_in_row_order(tmp_path):
    path = write_predictions(tmp_path / "p.csv", pd.DataFrame({"anything": [3, 1, 2]}))

    assert read_predictions(path, rows=3).tolist() == [3, 1, 2]


def test_prediction_column_is_picked_among_several(tmp_path):
    frame = pd.DataFrame({"id": ["a", "b"], "prediction": [0.2, 0.7]})

    assert read_predictions(write_predictions(tmp_path / "p.csv", frame), rows=2).tolist() == [
        0.2,
        0.7,
    ]


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"prediction": [1, 0]}), "has 2 rows, expected 3"),
        (pd.DataFrame({"prediction": [1.0, None, 0.0]}), "missing values"),
        (pd.DataFrame({"a": [1, 0, 1], "b": [0, 1, 0]}), "column named 'prediction'"),
    ],
)
def test_malformed_predictions_are_rejected(tmp_path, frame, message):
    path = write_predictions(tmp_path / "p.csv", frame)

    with pytest.raises(PredictionsError, match=message):
        read_predictions(path, rows=3)


def test_missing_predictions_file_is_reported(tmp_path):
    with pytest.raises(PredictionsError, match="was not written"):
        read_predictions(tmp_path / "absent.csv", rows=3)


def test_text_predictions_for_a_numeric_metric_are_rejected():
    with pytest.raises(PredictionsError, match="numeric predictions, got values such as 'high'"):
        evaluate(np.array(["high", "low"]), np.array([1.0, 0.0]), "rmse")


def test_error_about_the_labels_does_not_reveal_a_label_value():
    with pytest.raises(PredictionsError) as raised:
        evaluate(np.array([0.1, 0.9]), np.array(["secret-label", "x"]), "roc_auc")

    assert "secret-label" not in str(raised.value)
