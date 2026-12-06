"""Bootstrap intervals so results are reported with their variability."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

Metric = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class ConfidenceInterval:
    """A point estimate with a percentile bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float

    def __str__(self) -> str:
        percent = round(100 * self.confidence)
        return (
            f"{self.estimate:.3f} ({percent}% CI {self.lower:.3f} to {self.upper:.3f})"
        )


def _check(confidence: float, n_resamples: int) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10")


def bootstrap_metric(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    metric: Metric,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    random_state: int = 438,
) -> ConfidenceInterval:
    """Resample evaluation rows with replacement to measure metric spread.

    The interval answers "how much would this score move if we had drawn a
    different evaluation set of the same size?" It does not capture
    uncertainty from re-training the model.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        Observed values and predictions (or labels).
    metric : callable
        Function ``metric(y_true, y_pred) -> float``.
    n_resamples : int, default=1000
        Number of bootstrap resamples.
    confidence : float, default=0.95
        Coverage of the percentile interval.
    random_state : int, default=438
        Seed for the resampling.
    """

    _check(confidence, n_resamples)
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if truth.shape[0] != predicted.shape[0] or truth.shape[0] == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    rng = np.random.default_rng(random_state)
    n = truth.shape[0]
    scores = np.empty(n_resamples)
    for index in range(n_resamples):
        rows = rng.integers(0, n, size=n)
        scores[index] = metric(truth[rows], predicted[rows])
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(scores, [tail, 1.0 - tail])
    return ConfidenceInterval(
        estimate=float(metric(truth, predicted)),
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
    )


def paired_bootstrap_difference(
    y_true: ArrayLike,
    predictions_a: ArrayLike,
    predictions_b: ArrayLike,
    metric: Metric,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    random_state: int = 438,
) -> ConfidenceInterval:
    """Interval for ``metric(model A) - metric(model B)`` on the same rows.

    Both models are scored on the *same* resampled rows each time, which is a
    fairer comparison than two separate intervals. If the interval excludes
    zero, the difference is unlikely to be an accident of the evaluation set.
    """

    _check(confidence, n_resamples)
    truth = np.asarray(y_true)
    first = np.asarray(predictions_a)
    second = np.asarray(predictions_b)
    if not truth.shape[0] == first.shape[0] == second.shape[0] > 0:
        raise ValueError("All inputs must be non-empty and the same length")
    rng = np.random.default_rng(random_state)
    n = truth.shape[0]
    differences = np.empty(n_resamples)
    for index in range(n_resamples):
        rows = rng.integers(0, n, size=n)
        differences[index] = metric(truth[rows], first[rows]) - metric(
            truth[rows], second[rows]
        )
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(differences, [tail, 1.0 - tail])
    return ConfidenceInterval(
        estimate=float(metric(truth, first) - metric(truth, second)),
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
    )
