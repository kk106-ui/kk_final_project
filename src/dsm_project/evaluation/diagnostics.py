"""Error breakdowns used in the failure-analysis sections of the notebooks."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def error_by_group(
    y_true: ArrayLike, y_pred: ArrayLike, groups: ArrayLike, *, name: str = "group"
) -> pd.DataFrame:
    """Summarise regression errors separately for each subgroup.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        Observed and predicted values.
    groups : array-like of shape (n_samples,)
        Group label of each row (for example gender or an age band).
    name : str, default="group"
        Column name for the group labels in the output.

    Returns
    -------
    DataFrame
        One row per group with the count, mean absolute error, root mean
        squared error, and mean residual (positive = model underestimates).
    """

    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    labels = np.asarray(groups)
    if not truth.shape == predicted.shape == labels.shape:
        raise ValueError("y_true, y_pred, and groups must have the same shape")
    residual = truth - predicted
    table = pd.DataFrame({name: labels, "residual": residual})
    summary = table.groupby(name, observed=True)["residual"].agg(
        count="size",
        mae=lambda values: float(np.mean(np.abs(values))),
        rmse=lambda values: float(np.sqrt(np.mean(values**2))),
        mean_residual="mean",
    )
    return summary.reset_index()


def compare_estimators(
    estimators: Mapping[str, Any],
    train_x: ArrayLike,
    train_y: ArrayLike,
    eval_x: ArrayLike,
    eval_y: ArrayLike,
    metrics: Mapping[str, Callable[[np.ndarray, np.ndarray], float]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit every estimator on the same rows and score it on the same rows.

    Returns
    -------
    table : DataFrame
        One row per estimator with each metric and the fit time in seconds.
    predictions : dict of str to ndarray
        Evaluation-set predictions, kept for plots and paired comparisons.
    """

    rows = []
    predictions: dict[str, np.ndarray] = {}
    target = np.asarray(eval_y)
    for label, estimator in estimators.items():
        start = time.perf_counter()
        estimator.fit(train_x, train_y)
        seconds = time.perf_counter() - start
        predicted = np.asarray(estimator.predict(eval_x))
        predictions[label] = predicted
        row: dict[str, Any] = {"model": label}
        for metric_name, metric in metrics.items():
            row[metric_name] = metric(target, predicted)
        row["fit_seconds"] = seconds
        rows.append(row)
    return pd.DataFrame(rows), predictions


def permutation_importance(
    estimator: Any,
    X: pd.DataFrame,
    y: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_repeats: int = 5,
    random_state: int = 438,
) -> pd.DataFrame:
    """How much a fitted model's error grows when one column is shuffled.

    Shuffling a column breaks its link with the target while keeping its
    distribution, so the increase in error measures how much the model relies
    on that column. Unlike impurity-based tree importances, this works for any
    model and is computed on held-out data.

    Parameters
    ----------
    estimator : fitted model with ``predict``
    X : DataFrame of shape (n_samples, n_features)
        Held-out features.
    y : array-like of shape (n_samples,)
        Held-out targets.
    metric : callable
        Error metric where larger is worse, e.g. mean absolute error.
    n_repeats : int, default=5
        Number of independent shuffles per column.
    random_state : int, default=438
        Seed for the shuffles.

    Returns
    -------
    DataFrame
        Columns ``feature``, ``mean_increase``, ``std_increase``, sorted from
        most to least important.
    """

    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    rng = np.random.default_rng(random_state)
    target = np.asarray(y)
    reference = metric(target, np.asarray(estimator.predict(X)))
    rows = []
    for column in X.columns:
        increases = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            score = metric(target, np.asarray(estimator.predict(shuffled)))
            increases.append(score - reference)
        rows.append(
            {
                "feature": column,
                "mean_increase": float(np.mean(increases)),
                "std_increase": float(np.std(increases)),
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values("mean_increase", ascending=False, ignore_index=True)
