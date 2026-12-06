"""Reference predictions that every learned model has to beat.

Two kinds of baseline appear in the notebooks:

* a *statistical* baseline (predict the training mean or median), which shows
  how much error there is before any feature is used; and
* a *domain* baseline, the published heart-rate equation of Keytel et al.
  (2005), which shows what an exercise physiologist could predict without
  machine learning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

KILOJOULES_PER_KILOCALORIE = 4.184


def keytel_calories(
    is_male: ArrayLike,
    age: ArrayLike,
    weight: ArrayLike,
    heart_rate: ArrayLike,
    minutes: ArrayLike,
    *,
    minimum: float = 1.0,
) -> NDArray[np.float64]:
    """Energy expenditure predicted by the Keytel et al. (2005) equation.

    The equation was fitted to people exercising with a heart-rate monitor and
    gives kilojoules per minute separately for men and women:

    * men: ``-55.0969 + 0.6309 HR + 0.1988 W + 0.2017 A``
    * women: ``-20.4022 + 0.4472 HR - 0.1263 W + 0.074 A``

    where HR is heart rate (beats/min), W is weight (kg), and A is age (years).
    The result is converted to kilocalories and multiplied by the duration.

    Parameters
    ----------
    is_male : array-like of shape (n_samples,)
        1 (or True) for men and 0 (or False) for women.
    age, weight, heart_rate, minutes : array-like of shape (n_samples,)
        Age in years, weight in kilograms, heart rate in beats per minute, and
        session length in minutes.
    minimum : float, default=1.0
        Lower clip in kilocalories. At low heart rates the linear equation
        goes negative, which is physically meaningless.

    Returns
    -------
    ndarray of shape (n_samples,)
        Predicted kilocalories for each session.

    Raises
    ------
    ValueError
        If the inputs have different shapes or contain non-finite values.

    References
    ----------
    Keytel, L. R., et al. (2005). Prediction of energy expenditure from heart
    rate monitoring during submaximal exercise. *Journal of Sports Sciences*,
    23(3), 289-297. https://doi.org/10.1080/02640410470001730089
    """

    arrays = [
        np.asarray(values, dtype=float)
        for values in (is_male, age, weight, heart_rate, minutes)
    ]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("All inputs must have the same shape")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Inputs contain NaN or infinite values")
    male, age_, weight_, rate, duration = arrays
    kilojoules_per_minute = np.where(
        male > 0.5,
        -55.0969 + 0.6309 * rate + 0.1988 * weight_ + 0.2017 * age_,
        -20.4022 + 0.4472 * rate - 0.1263 * weight_ + 0.074 * age_,
    )
    kilocalories = kilojoules_per_minute / KILOJOULES_PER_KILOCALORIE * duration
    return np.clip(kilocalories, minimum, None)


def keytel_from_frame(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Apply :func:`keytel_calories` to a frame with the project's columns.

    Raises
    ------
    ValueError
        If ``Is_Male``, ``Age``, ``Weight``, ``Heart_Rate``, or ``Duration`` is
        missing.
    """

    needed = ("Is_Male", "Age", "Weight", "Heart_Rate", "Duration")
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns for the Keytel equation: {missing}")
    return keytel_calories(
        frame["Is_Male"],
        frame["Age"],
        frame["Weight"],
        frame["Heart_Rate"],
        frame["Duration"],
    )
