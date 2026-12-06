"""Model inputs and the low / medium / high calorie-burn label."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

# Gender enters the models as the numeric indicator Is_Male. User_ID is
# deliberately excluded: it identifies a person and carries no physiology.
FEATURE_COLUMNS: tuple[str, ...] = (
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
    "Is_Male",
)
TARGET_COLUMN = "Calories"
BURN_LEVEL_NAMES: tuple[str, ...] = ("low", "medium", "high")

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "Age": "age in years",
    "Height": "height in centimetres",
    "Weight": "body mass in kilograms",
    "Duration": "length of the session in minutes",
    "Heart_Rate": "heart rate during or after the session, beats per minute",
    "Body_Temp": "body temperature during or after the session, degrees Celsius",
    "Is_Male": "1 if the recorded gender is male, 0 if female",
}


INTERACTION_COLUMN = "Duration_x_Heart_Rate"


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs in a fixed column order.

    Raises
    ------
    ValueError
        If any feature column is missing.
    """

    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return frame.loc[:, list(FEATURE_COLUMNS)].astype(float)


def with_interaction(features: pd.DataFrame) -> pd.DataFrame:
    """Add the product of duration and heart rate as an extra column.

    Energy spent is roughly *rate x time*, and heart rate is a proxy for the
    rate. A linear model cannot form this product on its own, so the
    regression notebook adds it explicitly and checks whether it helps.

    Raises
    ------
    ValueError
        If ``Duration`` or ``Heart_Rate`` is missing.
    """

    for column in ("Duration", "Heart_Rate"):
        if column not in features.columns:
            raise ValueError(f"Missing feature column: {column}")
    expanded = features.copy()
    expanded[INTERACTION_COLUMN] = features["Duration"] * features["Heart_Rate"]
    return expanded


KEYTEL_TERMS: tuple[str, ...] = ("Heart_Rate", "Weight", "Age")


def keytel_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the *rate x time* design used by the Keytel et al. (2005) equation.

    Keytel's equation says energy per minute is linear in heart rate, weight,
    and age, with different coefficients for men and women, and total energy
    is that rate multiplied by the duration. Writing the rate as
    ``a + b*HR + c*W + d*A`` and multiplying by duration gives four products
    per gender, so ordinary least squares on these eight columns learns all
    eight rate coefficients directly from data:

    ``{gender}_Duration``, ``{gender}_Duration_x_Heart_Rate``,
    ``{gender}_Duration_x_Weight``, ``{gender}_Duration_x_Age``
    for gender in ``female``, ``male``. Each column is zero for the other
    gender. Dividing a fitted coefficient by the kJ-to-kcal factor is not
    needed: coefficients come out in kcal per minute per unit.

    Raises
    ------
    ValueError
        If ``Is_Male``, ``Duration``, ``Heart_Rate``, ``Weight``, or ``Age`` is
        missing.
    """

    needed = ("Is_Male", "Duration", *KEYTEL_TERMS)
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns for the Keytel design: {missing}")
    male = frame["Is_Male"].to_numpy(dtype=float)
    minutes = frame["Duration"].to_numpy(dtype=float)
    columns: dict[str, np.ndarray] = {}
    for gender, indicator in (("female", 1.0 - male), ("male", male)):
        columns[f"{gender}_Duration"] = indicator * minutes
        for term in KEYTEL_TERMS:
            values = frame[term].to_numpy(dtype=float)
            columns[f"{gender}_Duration_x_{term}"] = indicator * minutes * values
    return pd.DataFrame(columns, index=frame.index)


class BurnLevelBinner:
    """Turn calories into three ordered classes using training-set tertiles.

    The cutoffs are the 1/3 and 2/3 quantiles of the *training* calories,
    rounded to a friendly number so a user can read them ("under 50 kcal").

    Parameters
    ----------
    round_to : float, default=5.0
        Cutoffs are rounded to a multiple of this many kilocalories.

    Attributes
    ----------
    cutoffs_ : ndarray of shape (2,)
        Lower and upper cutoff. A session is ``low`` if calories < cutoffs_[0],
        ``high`` if calories >= cutoffs_[1], and ``medium`` otherwise.
    """

    def __init__(self, round_to: float = 5.0) -> None:
        self.round_to = round_to

    def fit(self, calories: ArrayLike) -> Self:
        """Learn the two cutoffs from training calories only."""

        if not self.round_to > 0:
            raise ValueError("round_to must be positive")
        values = np.asarray(calories, dtype=float)
        if values.ndim != 1 or values.size < 3:
            raise ValueError("calories must be a 1-D array with at least 3 values")
        if not np.isfinite(values).all():
            raise ValueError("calories contain NaN or infinite values")
        raw = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
        cutoffs = np.round(raw / self.round_to) * self.round_to
        if cutoffs[0] >= cutoffs[1]:
            raise ValueError("The rounded cutoffs collapsed; use a smaller round_to")
        self.cutoffs_ = cutoffs
        return self

    def transform(self, calories: ArrayLike) -> NDArray[np.int64]:
        """Return 0 (low), 1 (medium), or 2 (high) for each value."""

        if not hasattr(self, "cutoffs_"):
            raise RuntimeError("BurnLevelBinner is not fitted yet; call fit first")
        values = np.asarray(calories, dtype=float)
        return np.searchsorted(self.cutoffs_, values, side="right").astype(np.int64)

    def describe(self) -> dict[str, str]:
        """Return a readable rule for each level."""

        if not hasattr(self, "cutoffs_"):
            raise RuntimeError("BurnLevelBinner is not fitted yet; call fit first")
        low, high = (f"{value:g}" for value in self.cutoffs_)
        return {
            "low": f"Calories < {low} kcal",
            "medium": f"{low} <= Calories < {high} kcal",
            "high": f"Calories >= {high} kcal",
        }
