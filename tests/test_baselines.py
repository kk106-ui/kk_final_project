"""Tests for the published-formula baseline."""

import numpy as np
import pandas as pd
import pytest

from dsm_project.baselines import keytel_calories, keytel_from_frame


def test_keytel_matches_hand_calculation_for_men_and_women() -> None:
    # Man: 30 years, 80 kg, 150 bpm for 20 minutes.
    male_kj_per_min = -55.0969 + 0.6309 * 150 + 0.1988 * 80 + 0.2017 * 30
    # Woman: 30 years, 60 kg, 150 bpm for 20 minutes.
    female_kj_per_min = -20.4022 + 0.4472 * 150 - 0.1263 * 60 + 0.074 * 30
    expected = np.array([male_kj_per_min, female_kj_per_min]) / 4.184 * 20

    result = keytel_calories([1, 0], [30, 30], [80, 60], [150, 150], [20, 20])

    np.testing.assert_allclose(result, expected)


def test_keytel_scales_linearly_with_duration() -> None:
    short = keytel_calories([1], [40], [75], [140], [10])
    long = keytel_calories([1], [40], [75], [140], [30])

    np.testing.assert_allclose(long, 3 * short)


def test_keytel_clips_negative_energy_at_minimum() -> None:
    # A very low heart rate makes the male equation negative.
    result = keytel_calories([1], [20], [50], [40], [10], minimum=1.0)

    assert result[0] == 1.0


def test_keytel_from_frame_uses_project_columns() -> None:
    frame = pd.DataFrame(
        {
            "Is_Male": [0.0],
            "Age": [25],
            "Weight": [55],
            "Heart_Rate": [120],
            "Duration": [15],
        }
    )

    np.testing.assert_allclose(
        keytel_from_frame(frame), keytel_calories([0], [25], [55], [120], [15])
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (([1, 0], [30], [80], [150], [20]), "same shape"),
        (([1], [np.nan], [80], [150], [20]), "NaN"),
    ],
)
def test_keytel_rejects_bad_inputs(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        keytel_calories(*arguments)


def test_keytel_from_frame_reports_missing_columns() -> None:
    with pytest.raises(ValueError, match="Heart_Rate"):
        keytel_from_frame(pd.DataFrame({"Is_Male": [1.0], "Age": [30]}))
