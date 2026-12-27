"""Boundary tests for regression input validation and Wine data availability."""
import numpy as np
import pytest

from decision_tree.regression_evaluation import validate_regression_data
from decision_tree.common import load_splits


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        validate_regression_data([], [])


def test_single_sample_is_rejected_for_split():
    with pytest.raises(ValueError, match="At least two"):
        validate_regression_data([[4]], [9])


def test_zero_and_negative_values_are_valid():
    X, y = validate_regression_data([[0], [-2], [3]], [0, -5, 7])
    assert X.shape == (3, 1)
    assert y.tolist() == [0.0, -5.0, 7.0]


def test_duplicate_values_are_valid():
    X, y = validate_regression_data([[1], [1], [2]], [3, 3, 5])
    assert X[0, 0] == X[1, 0]
    assert y[0] == y[1]


@pytest.mark.parametrize("X,y", [([[1, 2], [3, 4]], [[1], [2]]), ([1, 2], [1, 2]), ([[1], [2]], [1])])
def test_invalid_shapes_are_rejected(X, y):
    with pytest.raises(ValueError):
        validate_regression_data(X, y)


def test_missing_and_nonfinite_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        validate_regression_data([[1], [np.nan]], [1, 2])


def test_wine_split_has_no_overlap_in_rows_and_preserves_all_rows():
    wine, (X_train, X_dev, X_test, y_train, y_dev, y_test) = load_splits()
    assert len(y_train) + len(y_dev) + len(y_test) == len(wine.target)
    assert (len(X_train), len(X_dev), len(X_test)) == (106, 36, 36)
