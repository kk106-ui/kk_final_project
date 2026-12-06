"""Reproducible train / validation / test partitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PARTITIONS = ("train", "validation", "test")


def train_validation_test_split(
    n_samples: int,
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    random_state: int = 438,
) -> NDArray[np.str_]:
    """Assign each row to exactly one partition using a seeded shuffle.

    Each row of the fitness data is a different person (``User_ID`` is unique),
    so rows are independent and a simple random split cannot put the same
    person in two partitions.

    Parameters
    ----------
    n_samples : int
        Number of rows to partition.
    validation_fraction, test_fraction : float, default=0.2
        Share of rows used for model selection and for the final, sealed
        evaluation. The rest are used for fitting.
    random_state : int, default=438
        Seed that makes the assignment repeatable.

    Returns
    -------
    ndarray of shape (n_samples,)
        ``"train"``, ``"validation"``, or ``"test"`` for each row.

    Raises
    ------
    ValueError
        If the fractions are not in (0, 1) or leave no training rows.
    """

    if n_samples < 3:
        raise ValueError("At least three rows are needed for three partitions")
    for name, value in (
        ("validation_fraction", validation_fraction),
        ("test_fraction", test_fraction),
    ):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must lie strictly between 0 and 1")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation_fraction + test_fraction must be below 1")

    n_test = max(1, int(round(test_fraction * n_samples)))
    n_validation = max(1, int(round(validation_fraction * n_samples)))
    if n_test + n_validation >= n_samples:
        raise ValueError("The requested fractions leave no training rows")

    order = np.random.default_rng(random_state).permutation(n_samples)
    labels = np.full(n_samples, "train", dtype=object)
    labels[order[:n_test]] = "test"
    labels[order[n_test : n_test + n_validation]] = "validation"
    return labels.astype(str)


@dataclass(frozen=True)
class DataSplit:
    """The three partitions of one dataset, kept together."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, column: str = "Partition") -> DataSplit:
        """Separate a frame that already has a partition column."""

        unknown = set(frame[column]) - set(PARTITIONS)
        if unknown:
            raise ValueError(f"Unknown partition labels: {sorted(unknown)}")
        parts = {
            name: frame.loc[frame[column] == name].reset_index(drop=True)
            for name in PARTITIONS
        }
        return cls(**parts)

    def sizes(self) -> dict[str, int]:
        """Return the number of rows in each partition."""

        return {name: len(getattr(self, name)) for name in PARTITIONS}

    @property
    def development(self) -> pd.DataFrame:
        """Training and validation rows together, used to refit a chosen model."""

        return pd.concat([self.train, self.validation], ignore_index=True)
