"""Input checks shared by every student-implemented estimator.

Keeping validation in one place means every algorithm rejects bad input with
the same kind of exception and the same wording, which also makes the failure
tests in ``tests/`` uniform.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NotFittedError(RuntimeError):
    """Raised when a model is used before ``fit`` has been called."""


def check_features(
    features: ArrayLike, *, name: str = "X", min_samples: int = 1
) -> NDArray[np.float64]:
    """Convert features to a finite two-dimensional float array.

    Parameters
    ----------
    features : array-like of shape (n_samples, n_features)
        Feature matrix, for example a NumPy array or pandas DataFrame.
    name : str, default="X"
        Name used in error messages.
    min_samples : int, default=1
        Smallest acceptable number of rows.

    Returns
    -------
    ndarray of shape (n_samples, n_features)
        A float64 copy-free view when possible.

    Raises
    ------
    ValueError
        If the array is not two-dimensional, is too small, or contains NaN or
        infinite values.
    """

    try:
        array = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only numeric values") from error
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional (n_samples, n_features); "
            f"got shape {array.shape}"
        )
    if array.shape[0] < min_samples:
        raise ValueError(
            f"{name} needs at least {min_samples} rows; got {array.shape[0]}"
        )
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature column")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def check_regression_targets(targets: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Return finite one-dimensional float targets aligned with the features."""

    try:
        array = np.asarray(targets, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("y must contain only numeric values") from error
    if array.ndim != 1:
        raise ValueError(f"y must be one-dimensional; got shape {array.shape}")
    if array.shape[0] != n_samples:
        raise ValueError(f"X has {n_samples} rows but y has {array.shape[0]} values")
    if not np.isfinite(array).all():
        raise ValueError("y contains NaN or infinite values")
    return array


def check_class_labels(
    targets: ArrayLike, n_samples: int, *, min_classes: int = 2
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """Encode class labels as integers ``0..K-1``.

    Returns
    -------
    classes : ndarray of shape (n_classes,)
        Sorted unique labels; ``classes[k]`` is the label encoded as ``k``.
    encoded : ndarray of shape (n_samples,)
        Integer code of every observation.
    """

    array = np.asarray(targets)
    if array.ndim != 1:
        raise ValueError(f"y must be one-dimensional; got shape {array.shape}")
    if array.shape[0] != n_samples:
        raise ValueError(f"X has {n_samples} rows but y has {array.shape[0]} labels")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("y contains NaN or infinite values")
    classes, encoded = np.unique(array, return_inverse=True)
    if classes.shape[0] < min_classes:
        raise ValueError(
            f"y must contain at least {min_classes} classes; got {classes.shape[0]}"
        )
    return classes, encoded.astype(np.int64)


def check_is_fitted(estimator: object, attribute: str) -> None:
    """Raise :class:`NotFittedError` unless ``attribute`` exists on the model."""

    if not hasattr(estimator, attribute):
        raise NotFittedError(
            f"This {type(estimator).__name__} is not fitted yet; call fit first"
        )


def check_feature_count(estimator: object, features: NDArray[np.float64]) -> None:
    """Ensure prediction-time data has the same columns as training data."""

    expected = estimator.n_features_in_
    if features.shape[1] != expected:
        raise ValueError(
            f"X has {features.shape[1]} features, but "
            f"{type(estimator).__name__} was fitted with {expected}"
        )


def check_int(value: Any, name: str, *, minimum: int = 1) -> int:
    """Validate an integer hyperparameter that must be at least ``minimum``."""

    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer; got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value}")
    return int(value)


def check_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    inclusive_minimum: bool = True,
    inclusive_maximum: bool = True,
) -> float:
    """Validate a real-valued hyperparameter against optional bounds."""

    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise ValueError(f"{name} must be a number; got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value}")
    if minimum is not None:
        too_small = number < minimum if inclusive_minimum else number <= minimum
        if too_small:
            relation = ">=" if inclusive_minimum else ">"
            raise ValueError(f"{name} must be {relation} {minimum}; got {value}")
    if maximum is not None:
        too_large = number > maximum if inclusive_maximum else number >= maximum
        if too_large:
            relation = "<=" if inclusive_maximum else "<"
            raise ValueError(f"{name} must be {relation} {maximum}; got {value}")
    return number


def check_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    """Validate a string hyperparameter drawn from a fixed set of options."""

    if value not in choices:
        options = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be one of {options}; got {value!r}")
    return str(value)


def check_random_state(seed: int | None) -> np.random.Generator:
    """Return a NumPy generator so that every random step is reproducible.

    Parameters
    ----------
    seed : int or None
        ``None`` draws fresh entropy; an integer makes results repeatable.
    """

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int | np.integer)
    ):
        raise ValueError(f"random_state must be an integer or None; got {seed!r}")
    return np.random.default_rng(seed)
