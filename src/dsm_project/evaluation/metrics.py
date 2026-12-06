"""Evaluation metrics written out explicitly so their definitions are visible.

Each function is checked against scikit-learn in ``tests/test_evaluation.py``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _paired(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[NDArray, NDArray]:
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if truth.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if truth.shape != predicted.shape:
        raise ValueError(
            f"y_true has {truth.shape[0]} values but y_pred has {predicted.shape[0]}"
        )
    if truth.size == 0:
        raise ValueError("Metrics need at least one observation")
    return truth, predicted


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Average absolute error, :math:`\frac1n\sum_i |y_i - \hat y_i|`.

    In this project the unit is kilocalories, so an MAE of 10 means a typical
    estimate is off by about 10 kcal.
    """

    truth, predicted = _paired(y_true, y_pred)
    return float(np.mean(np.abs(truth.astype(float) - predicted.astype(float))))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Square root of the mean squared error; penalises large misses more."""

    truth, predicted = _paired(y_true, y_pred)
    residual = truth.astype(float) - predicted.astype(float)
    return float(np.sqrt(np.mean(residual**2)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Coefficient of determination :math:`1 - SS_{res} / SS_{tot}`.

    Compares the model with always predicting the mean of ``y_true``.
    """

    truth, predicted = _paired(y_true, y_pred)
    truth = truth.astype(float)
    total = float(np.sum((truth - truth.mean()) ** 2))
    residual = float(np.sum((truth - predicted.astype(float)) ** 2))
    if total == 0.0:
        return 1.0 if residual == 0.0 else 0.0
    return 1.0 - residual / total


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of observations whose predicted label is correct."""

    truth, predicted = _paired(y_true, y_pred)
    return float(np.mean(truth == predicted))


def confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike, labels: ArrayLike | None = None
) -> NDArray[np.int64]:
    """Count table whose entry ``[i, j]`` is how often class i was predicted j.

    Parameters
    ----------
    labels : array-like, optional
        Row and column order. Defaults to the sorted labels that appear.
    """

    truth, predicted = _paired(y_true, y_pred)
    order = (
        np.unique(np.concatenate([truth, predicted]))
        if labels is None
        else np.asarray(labels)
    )
    position = {label: index for index, label in enumerate(order.tolist())}
    matrix = np.zeros((len(order), len(order)), dtype=np.int64)
    for actual, guess in zip(truth.tolist(), predicted.tolist(), strict=True):
        if actual in position and guess in position:
            matrix[position[actual], position[guess]] += 1
    return matrix


def per_class_precision_recall_f1(
    y_true: ArrayLike, y_pred: ArrayLike, labels: ArrayLike | None = None
) -> dict[str, NDArray[np.float64]]:
    """Precision, recall, and F1 for every class (0 where undefined)."""

    matrix = confusion_matrix(y_true, y_pred, labels).astype(float)
    true_positive = np.diag(matrix)
    predicted_count = matrix.sum(axis=0)
    actual_count = matrix.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted_count > 0, true_positive / predicted_count, 0.0)
        recall = np.where(actual_count > 0, true_positive / actual_count, 0.0)
        denominator = precision + recall
        f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def balanced_accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Average recall over the classes present in ``y_true``.

    Unlike plain accuracy, a model cannot score well by ignoring a small class.
    """

    truth, _ = _paired(y_true, y_pred)
    labels = np.unique(truth)
    recall = per_class_precision_recall_f1(y_true, y_pred, labels)["recall"]
    return float(np.mean(recall))


def macro_f1_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Unweighted mean of the per-class F1 scores."""

    truth, predicted = _paired(y_true, y_pred)
    labels = np.unique(np.concatenate([truth, predicted]))
    return float(np.mean(per_class_precision_recall_f1(truth, predicted, labels)["f1"]))


def log_loss(
    y_true: ArrayLike,
    probabilities: ArrayLike,
    labels: ArrayLike,
    *,
    eps: float = 1e-15,
) -> float:
    r"""Average negative log-probability given to the true class.

    .. math:: -\frac1n \sum_i \log \hat p_{i, y_i}

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Column ``k`` holds the probability of ``labels[k]``.
    labels : array-like of shape (n_classes,)
        Class order used by the probability columns.
    """

    truth = np.asarray(y_true)
    matrix = np.asarray(probabilities, dtype=float)
    order = np.asarray(labels)
    if matrix.ndim != 2 or matrix.shape != (truth.shape[0], order.shape[0]):
        raise ValueError("probabilities must have shape (n_samples, n_classes)")
    position = {label: index for index, label in enumerate(order.tolist())}
    try:
        columns = np.array([position[label] for label in truth.tolist()])
    except KeyError as error:
        raise ValueError(f"Label {error.args[0]!r} is not in labels") from error
    chosen = np.clip(matrix[np.arange(truth.shape[0]), columns], eps, 1.0)
    return float(-np.mean(np.log(chosen)))
