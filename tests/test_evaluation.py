"""Metric definitions, bootstrap intervals, and diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as trusted

from dsm_project.evaluation import (
    accuracy_score,
    balanced_accuracy_score,
    bootstrap_metric,
    compare_estimators,
    confusion_matrix,
    error_by_group,
    log_loss,
    macro_f1_score,
    mean_absolute_error,
    paired_bootstrap_difference,
    permutation_importance,
    r2_score,
    root_mean_squared_error,
)

RNG = np.random.default_rng(438)
Y = RNG.normal(100, 30, size=300)
PRED = Y + RNG.normal(0, 10, size=300)
LABELS = RNG.integers(0, 3, size=300)
GUESSES = np.where(RNG.random(300) < 0.7, LABELS, RNG.integers(0, 3, size=300))


def test_regression_metrics_by_hand() -> None:
    truth, guess = [1.0, 2.0, 3.0], [2.0, 2.0, 5.0]
    assert mean_absolute_error(truth, guess) == pytest.approx(1.0)
    assert root_mean_squared_error(truth, guess) == pytest.approx(np.sqrt(5 / 3))
    # SS_res = 1 + 0 + 4 = 5, SS_tot = 2 -> R^2 = 1 - 5/2.
    assert r2_score(truth, guess) == pytest.approx(-1.5)


def test_regression_metrics_match_trusted_library() -> None:
    assert mean_absolute_error(Y, PRED) == pytest.approx(
        trusted.mean_absolute_error(Y, PRED)
    )
    assert root_mean_squared_error(Y, PRED) == pytest.approx(
        trusted.root_mean_squared_error(Y, PRED)
    )
    assert r2_score(Y, PRED) == pytest.approx(trusted.r2_score(Y, PRED))


def test_classification_metrics_match_trusted_library() -> None:
    assert accuracy_score(LABELS, GUESSES) == pytest.approx(
        trusted.accuracy_score(LABELS, GUESSES)
    )
    assert balanced_accuracy_score(LABELS, GUESSES) == pytest.approx(
        trusted.balanced_accuracy_score(LABELS, GUESSES)
    )
    assert macro_f1_score(LABELS, GUESSES) == pytest.approx(
        trusted.f1_score(LABELS, GUESSES, average="macro")
    )
    np.testing.assert_array_equal(
        confusion_matrix(LABELS, GUESSES, labels=[0, 1, 2]),
        trusted.confusion_matrix(LABELS, GUESSES, labels=[0, 1, 2]),
    )
    probabilities = RNG.dirichlet([1, 1, 1], size=300)
    assert log_loss(LABELS, probabilities, labels=[0, 1, 2]) == pytest.approx(
        trusted.log_loss(LABELS, probabilities, labels=[0, 1, 2])
    )


def test_metric_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="values"):
        mean_absolute_error([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="at least one"):
        accuracy_score([], [])
    with pytest.raises(ValueError, match="not in labels"):
        log_loss([5], [[0.5, 0.5]], labels=[0, 1])


def test_bootstrap_interval_brackets_the_estimate_and_is_reproducible() -> None:
    first = bootstrap_metric(Y, PRED, mean_absolute_error, n_resamples=300)
    second = bootstrap_metric(Y, PRED, mean_absolute_error, n_resamples=300)
    assert first == second
    assert first.lower < first.estimate < first.upper
    assert "95% CI" in str(first)
    narrower = bootstrap_metric(
        Y, PRED, mean_absolute_error, n_resamples=300, confidence=0.5
    )
    assert narrower.upper - narrower.lower < first.upper - first.lower


def test_paired_difference_detects_a_clearly_better_model() -> None:
    worse = Y + RNG.normal(0, 25, size=300)
    gap = paired_bootstrap_difference(
        Y, worse, PRED, mean_absolute_error, n_resamples=300
    )
    assert gap.estimate > 0 and gap.lower > 0  # model A clearly has larger error
    same = paired_bootstrap_difference(
        Y, PRED, PRED, mean_absolute_error, n_resamples=50
    )
    assert same.estimate == same.lower == same.upper == 0.0


def test_error_by_group_summarises_each_group() -> None:
    table = error_by_group([10, 20, 30, 40], [12, 18, 30, 30], ["a", "a", "b", "b"])
    a = table.set_index("group").loc["a"]
    b = table.set_index("group").loc["b"]
    assert a["count"] == 2 and a["mae"] == pytest.approx(2.0)
    assert a["mean_residual"] == pytest.approx(0.0)
    assert b["rmse"] == pytest.approx(np.sqrt(50.0))
    assert b["mean_residual"] == pytest.approx(5.0)  # positive = underestimate


def test_compare_estimators_scores_every_model_on_the_same_rows() -> None:
    from dsm_project.algorithms.baselines import MeanRegressor
    from dsm_project.algorithms.student import LinearRegression

    X = RNG.normal(size=(100, 2))
    y = 3 * X[:, 0] + 1
    table, predictions = compare_estimators(
        {"mean": MeanRegressor(), "linear": LinearRegression()},
        X[:80],
        y[:80],
        X[80:],
        y[80:],
        {"mae": mean_absolute_error},
    )
    assert list(table["model"]) == ["mean", "linear"]
    assert table.set_index("model").loc["linear", "mae"] < 1e-8
    assert predictions["mean"].shape == (20,)


def test_permutation_importance_finds_the_only_useful_column() -> None:
    import pandas as pd

    from dsm_project.algorithms.student import LinearRegression

    X = pd.DataFrame({"signal": RNG.normal(size=200), "noise": RNG.normal(size=200)})
    y = 5 * X["signal"].to_numpy()
    model = LinearRegression().fit(X, y)
    table = permutation_importance(model, X, y, mean_absolute_error, n_repeats=3)
    assert list(table["feature"]) == ["signal", "noise"]
    assert table.loc[0, "mean_increase"] > 1.0
    assert abs(table.loc[1, "mean_increase"]) < 1e-6
