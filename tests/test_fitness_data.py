"""Data-contract tests for the fitness pipeline, run on the CI-safe fixture."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import (
    download_fitness_data,
    load_fitness_data,
    load_project_dataset,
    merge_fitness_tables,
    read_raw_fitness_files,
    train_validation_test_split,
    verify_fitness_files,
)
from dsm_project.data import fitness as fitness_module
from dsm_project.features import (
    FEATURE_COLUMNS,
    INTERACTION_COLUMN,
    BurnLevelBinner,
    feature_matrix,
    keytel_features,
    with_interaction,
)
from dsm_project.paths import find_project_root

ROOT = find_project_root(Path(__file__))
FIXTURE = ROOT / "data/fixtures/fitness"


@pytest.fixture
def raw_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return read_raw_fitness_files(FIXTURE)


def test_fixture_loads_through_the_project_adapter() -> None:
    config = load_config(ROOT / "configs/fixture.toml")
    dataset = load_project_dataset(config)
    assert len(dataset.observations) == 240
    assert dataset.tasks["regression"].target_column == "Calories"
    assert dataset.tasks["classification"].kind is TaskKind.CLASSIFICATION
    assert dataset.tasks["unsupervised"].target_column is None
    assert dataset.tasks["regression"].feature_columns == FEATURE_COLUMNS
    assert "User_ID" not in FEATURE_COLUMNS and "Calories" not in FEATURE_COLUMNS


def test_merge_produces_one_validated_row_per_session(raw_tables) -> None:
    exercise, calories = raw_tables
    merged = merge_fitness_tables(exercise, calories)
    assert len(merged) == len(exercise)
    assert merged["User_ID"].is_unique
    assert set(merged["Is_Male"]) <= {0.0, 1.0}
    assert (merged["Is_Male"] == 1.0).equals(merged["Gender"] == "male")
    # The calorie table was shuffled; the merge must still match by ID.
    lookup = calories.set_index("User_ID")["Calories"]
    np.testing.assert_allclose(merged["Calories"], lookup.loc[merged["User_ID"]].values)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda e, c: (e.drop(columns="Heart_Rate"), c), "missing columns"),
        (lambda e, c: (pd.concat([e, e.iloc[[0]]]), c), "duplicated User_IDs"),
        (lambda e, c: (e.iloc[1:], c), "do not describe the same sessions"),
        (lambda e, c: (e.assign(Gender=["robot"] + list(e.Gender[1:])), c), "Gender"),
        (
            lambda e, c: (e.assign(Body_Temp=[60.0] + list(e.Body_Temp[1:])), c),
            "plausible",
        ),
        (
            lambda e, c: (e.assign(Age=[np.nan] + list(e.Age[1:])), c),
            "missing or non-numeric",
        ),
        (
            lambda e, c: (e, c.assign(Calories=["lots"] + list(c.Calories[1:]))),
            "non-numeric",
        ),
    ],
    ids=[
        "missing-column",
        "duplicate-id",
        "unmatched-id",
        "bad-gender",
        "out-of-range",
        "missing-value",
        "text-value",
    ],
)
def test_merge_rejects_broken_inputs(raw_tables, mutate, message) -> None:
    exercise, calories = raw_tables
    broken_exercise, broken_calories = mutate(exercise.copy(), calories.copy())
    with pytest.raises(ValueError, match=message):
        merge_fitness_tables(broken_exercise, broken_calories)


def test_partitions_are_disjoint_complete_and_reproducible() -> None:
    labels = train_validation_test_split(1000, random_state=1)
    again = train_validation_test_split(1000, random_state=1)
    other = train_validation_test_split(1000, random_state=2)
    np.testing.assert_array_equal(labels, again)
    assert not np.array_equal(labels, other)
    counts = pd.Series(labels).value_counts()
    assert counts.to_dict() == {"train": 600, "validation": 200, "test": 200}


@pytest.mark.parametrize(("validation", "test"), [(0.0, 0.2), (0.2, 1.0), (0.5, 0.5)])
def test_invalid_split_fractions_are_rejected(validation, test) -> None:
    with pytest.raises(ValueError):
        train_validation_test_split(
            100, validation_fraction=validation, test_fraction=test
        )


def test_burn_level_cutoffs_come_from_training_rows_only() -> None:
    config = load_config(ROOT / "configs/fixture.toml")
    data = load_fitness_data(config)
    train = data.split.train["Calories"]
    expected = np.round(np.quantile(train, [1 / 3, 2 / 3]) / 5) * 5
    np.testing.assert_allclose(data.binner.cutoffs_, expected)
    # Changing test-set calories must not move the cutoffs.
    altered = data.frame.copy()
    altered.loc[altered["Partition"] == "test", "Calories"] = 2999.0
    refit = BurnLevelBinner().fit(
        altered.loc[altered["Partition"] == "train", "Calories"]
    )
    np.testing.assert_allclose(refit.cutoffs_, data.binner.cutoffs_)
    sizes = data.split.sizes()
    assert sum(sizes.values()) == len(data.frame)
    assert set(data.frame["Burn_Level"]) <= {0, 1, 2}


def test_burn_level_binner_boundaries() -> None:
    binner = BurnLevelBinner(round_to=10).fit(np.arange(1, 301, dtype=float))
    np.testing.assert_allclose(binner.cutoffs_, [100.0, 200.0])
    np.testing.assert_array_equal(
        binner.transform([99.9, 100.0, 199.9, 200.0]), [0, 1, 1, 2]
    )
    assert binner.describe()["low"] == "Calories < 100 kcal"
    with pytest.raises(RuntimeError, match="not fitted"):
        BurnLevelBinner().transform([1.0])
    with pytest.raises(ValueError, match="round_to"):
        BurnLevelBinner(round_to=0).fit([1.0, 2.0, 3.0])


def test_feature_matrix_has_fixed_order_and_rejects_missing_columns(raw_tables) -> None:
    merged = merge_fitness_tables(*raw_tables)
    features = feature_matrix(merged)
    assert tuple(features.columns) == FEATURE_COLUMNS
    with pytest.raises(ValueError, match="Missing feature"):
        feature_matrix(merged.drop(columns="Duration"))


def test_checksum_verification_detects_changed_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download-data"):
        verify_fitness_files(tmp_path)
    for name in ("raw_exercise.csv", "raw_calories.csv"):
        (tmp_path / name).write_text("User_ID\n1\n")
    with pytest.raises(ValueError, match="pinned dataset revision"):
        verify_fitness_files(tmp_path)


def test_download_uses_pinned_urls_and_rejects_bad_bytes(tmp_path, monkeypatch) -> None:
    requested: list[str] = []

    def fake_urlopen(url: str, timeout: float):
        requested.append(url)
        return io.BytesIO(b"not the real file")

    monkeypatch.setattr(fitness_module.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError, match="sha256"):
        download_fitness_data(tmp_path)
    assert requested[0].endswith(
        f"/resolve/{fitness_module.HF_REVISION}/raw_exercise.csv"
    )
    # A failed download leaves no partial or bad file behind.
    assert list(tmp_path.iterdir()) == []


def test_project_root_is_found_from_subfolders(tmp_path: Path) -> None:
    assert find_project_root(ROOT / "notebooks") == ROOT
    with pytest.raises(FileNotFoundError):
        find_project_root(tmp_path)


def test_interaction_feature_is_duration_times_heart_rate(raw_tables) -> None:
    features = feature_matrix(merge_fitness_tables(*raw_tables))
    expanded = with_interaction(features)
    np.testing.assert_allclose(
        expanded[INTERACTION_COLUMN], features["Duration"] * features["Heart_Rate"]
    )
    assert INTERACTION_COLUMN not in features.columns  # input left unchanged
    with pytest.raises(ValueError, match="Heart_Rate"):
        with_interaction(features.drop(columns="Heart_Rate"))


def test_keytel_features_are_gender_specific_rate_times_duration(raw_tables) -> None:
    sessions = merge_fitness_tables(*raw_tables)
    design = keytel_features(sessions)

    assert design.shape == (len(sessions), 8)
    male = sessions["Is_Male"].to_numpy() == 1.0
    # Each gender's columns are exactly zero for the other gender.
    assert (design.filter(like="female_").to_numpy()[male] == 0).all()
    assert (design.filter(regex="^male_").to_numpy()[~male] == 0).all()
    np.testing.assert_allclose(
        design["male_Duration_x_Weight"][male],
        (sessions["Duration"] * sessions["Weight"])[male],
    )
    with pytest.raises(ValueError, match="Age"):
        keytel_features(sessions.drop(columns="Age"))


def test_least_squares_on_keytel_features_recovers_the_fixture_formula(
    raw_tables,
) -> None:
    # The fixture labels are the rounded Keytel equation, so least squares on
    # the matching design must recover its coefficients (in kcal per minute).
    sessions = merge_fitness_tables(*raw_tables)
    design = keytel_features(sessions).to_numpy()
    coefficients = np.linalg.lstsq(design, sessions["Calories"], rcond=None)[0]
    fitted = design @ coefficients

    assert np.mean(np.abs(fitted - sessions["Calories"])) < 0.5  # rounding only
    named = pd.Series(coefficients, index=keytel_features(sessions).columns)
    np.testing.assert_allclose(
        named["male_Duration_x_Heart_Rate"], 0.6309 / 4.184, rtol=0.02
    )
    np.testing.assert_allclose(
        named["female_Duration_x_Heart_Rate"], 0.4472 / 4.184, rtol=0.02
    )
