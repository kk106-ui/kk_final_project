"""Download, verify, merge, and validate the Calorie Burnt 15k dataset.

The raw data are two CSV files published on Hugging Face. They are never
committed to Git; instead this module downloads a pinned revision and checks
SHA-256 hashes, so every run of the project sees byte-for-byte the same data.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.splits import DataSplit, train_validation_test_split
from dsm_project.features import (
    BURN_LEVEL_NAMES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    BurnLevelBinner,
)

HF_REPOSITORY = "mnemoraorg/calorie-burnt-15k"
# Pinning the commit means a later edit on Hugging Face cannot silently
# change our results.
HF_REVISION = "9dca55da9b358b69ec4b1473e586255ba5bca8d1"
EXPECTED_SHA256: Mapping[str, str] = {
    "raw_exercise.csv": (
        "06474179d32aba1f941bc528765886d44f424fbd39e56697cd6f4c5f67d46a56"
    ),
    "raw_calories.csv": (
        "aaae7b1c1502cab499ef7b68ddc118d13596b47855968a142a6db1424eba13c9"
    ),
}

EXERCISE_COLUMNS = (
    "User_ID",
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
)
CALORIES_COLUMNS = ("User_ID", "Calories")
NUMERIC_COLUMNS = (
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
    "Calories",
)

# Physiologically generous limits. They are wide on purpose: the goal is to
# catch unit mistakes or corrupted rows (a 4000-cm person, a 60 C body), not to
# throw away unusual but real sessions.
PLAUSIBLE_RANGES: Mapping[str, tuple[float, float]] = {
    "Age": (10.0, 100.0),
    "Height": (100.0, 250.0),
    "Weight": (30.0, 250.0),
    "Duration": (0.0, 300.0),
    "Heart_Rate": (30.0, 230.0),
    "Body_Temp": (34.0, 43.0),
    "Calories": (0.0, 3000.0),
}


def source_url(filename: str, revision: str = HF_REVISION) -> str:
    """Return the immutable download URL of one raw file.

    Parameters
    ----------
    filename : str
        ``"raw_exercise.csv"`` or ``"raw_calories.csv"``.
    revision : str, default=HF_REVISION
        Hugging Face commit to download from.
    """

    if filename not in EXPECTED_SHA256:
        raise ValueError(f"Unknown dataset file: {filename!r}")
    return (
        f"https://huggingface.co/datasets/{HF_REPOSITORY}/resolve/{revision}/{filename}"
    )


def sha256_of(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_fitness_files(directory: str | Path) -> None:
    """Check that both raw files exist and match the pinned hashes.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    ValueError
        If a file's contents differ from the pinned revision.
    """

    folder = Path(directory)
    for filename, expected in EXPECTED_SHA256.items():
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Run `uv run dsm-project download-data`."
            )
        actual = sha256_of(path)
        if actual != expected:
            raise ValueError(
                f"{path} does not match the pinned dataset revision "
                f"(sha256 {actual[:12]}... != {expected[:12]}...). Delete it and "
                "run `uv run dsm-project download-data` again."
            )


def download_fitness_data(
    directory: str | Path,
    *,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> dict[str, Path]:
    """Download the pinned raw files into ``directory`` and verify them.

    Files that already exist with the correct hash are kept, so the function
    is cheap to call at the start of every notebook or CI job.

    Parameters
    ----------
    directory : str or Path
        Destination folder, normally ``data/local``.
    overwrite : bool, default=False
        Download again even when a verified copy exists.
    timeout : float, default=60.0
        Network timeout in seconds for each file.

    Returns
    -------
    dict of str to Path
        Location of each verified file.

    Raises
    ------
    ValueError
        If a downloaded file does not match its expected hash. The bad file
        is deleted rather than left in place.
    """

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, expected in EXPECTED_SHA256.items():
        destination = folder / filename
        if (
            destination.is_file()
            and not overwrite
            and sha256_of(destination) == expected
        ):
            paths[filename] = destination
            continue
        # Write to a temporary file first so an interrupted download never
        # leaves a half-written CSV that looks valid.
        handle, temporary_name = tempfile.mkstemp(dir=folder, suffix=".part")
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            with urllib.request.urlopen(source_url(filename), timeout=timeout) as reply:
                temporary.write_bytes(reply.read())
            actual = sha256_of(temporary)
            if actual != expected:
                raise ValueError(
                    f"Downloaded {filename} has sha256 {actual}, expected {expected}"
                )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        paths[filename] = destination
    return paths


def read_raw_fitness_files(directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the exercise and calorie tables without modifying them."""

    folder = Path(directory)
    exercise = pd.read_csv(folder / "raw_exercise.csv")
    calories = pd.read_csv(folder / "raw_calories.csv")
    return exercise, calories


def merge_fitness_tables(
    exercise: pd.DataFrame, calories: pd.DataFrame
) -> pd.DataFrame:
    """Join the two raw tables and enforce the dataset's data contract.

    Parameters
    ----------
    exercise : DataFrame
        One row per session with ``EXERCISE_COLUMNS``.
    calories : DataFrame
        One row per session with ``User_ID`` and ``Calories``.

    Returns
    -------
    DataFrame
        One validated row per session, with the extra numeric column
        ``Is_Male`` (1 for male, 0 for female) so models can use gender.

    Raises
    ------
    ValueError
        If columns are missing, IDs are duplicated or unmatched, gender has an
        unexpected value, or a measurement is missing, non-numeric, or outside
        ``PLAUSIBLE_RANGES``.
    """

    for name, table, columns in (
        ("exercise", exercise, EXERCISE_COLUMNS),
        ("calories", calories, CALORIES_COLUMNS),
    ):
        missing = [column for column in columns if column not in table.columns]
        if missing:
            raise ValueError(f"The {name} table is missing columns: {missing}")
        if table["User_ID"].isna().any():
            raise ValueError(f"The {name} table has missing User_ID values")
        if not table["User_ID"].is_unique:
            duplicates = int(table["User_ID"].duplicated().sum())
            raise ValueError(f"The {name} table has {duplicates} duplicated User_IDs")

    exercise_ids = set(exercise["User_ID"])
    calorie_ids = set(calories["User_ID"])
    if exercise_ids != calorie_ids:
        raise ValueError(
            "The tables do not describe the same sessions: "
            f"{len(exercise_ids - calorie_ids)} exercise rows have no calories and "
            f"{len(calorie_ids - exercise_ids)} calorie rows have no exercise data"
        )

    merged = exercise.loc[:, list(EXERCISE_COLUMNS)].merge(
        calories.loc[:, list(CALORIES_COLUMNS)],
        on="User_ID",
        how="inner",
        validate="one_to_one",
    )

    gender = merged["Gender"].astype(str).str.strip().str.lower()
    unexpected = sorted(set(gender) - {"male", "female"})
    if unexpected:
        raise ValueError(f"Unexpected Gender values: {unexpected}")
    merged["Gender"] = gender

    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(merged[column], errors="coerce")
        if values.isna().any():
            count = int(values.isna().sum())
            raise ValueError(f"{column} has {count} missing or non-numeric values")
        low, high = PLAUSIBLE_RANGES[column]
        outside = int(((values < low) | (values > high)).sum())
        if outside:
            raise ValueError(
                f"{column} has {outside} values outside the plausible range "
                f"[{low}, {high}]"
            )
        merged[column] = values.astype(float)

    merged.insert(2, "Is_Male", (merged["Gender"] == "male").astype(float))
    return merged


@dataclass(frozen=True)
class FitnessData:
    """Validated observations together with the frozen experimental design.

    Attributes
    ----------
    frame : DataFrame
        Every session, plus ``Partition`` ("train", "validation", "test") and
        ``Burn_Level`` (0 = low, 1 = medium, 2 = high).
    split : DataSplit
        The same rows separated by partition.
    binner : BurnLevelBinner
        Calorie cutoffs learned from the training partition only.
    """

    frame: pd.DataFrame
    split: DataSplit
    binner: BurnLevelBinner


def prepare_fitness_data(
    raw: pd.DataFrame,
    *,
    random_state: int = 438,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    round_to: float = 5.0,
) -> FitnessData:
    """Partition validated sessions and attach the classification label.

    The calorie cutoffs that define low/medium/high are learned from the
    training rows only, so nothing about the validation or test calories
    leaks into the task definition.
    """

    labels = train_validation_test_split(
        len(raw),
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        random_state=random_state,
    )
    frame = raw.copy()
    frame["Partition"] = labels
    training_calories = frame.loc[frame["Partition"] == "train", TARGET_COLUMN]
    binner = BurnLevelBinner(round_to=round_to).fit(training_calories)
    frame["Burn_Level"] = binner.transform(frame[TARGET_COLUMN])
    split = DataSplit.from_frame(frame)
    return FitnessData(frame=frame, split=split, binner=binner)


def load_fitness_data(config: ProjectConfig) -> FitnessData:
    """Load, verify, validate, and partition the configured fitness data."""

    directory = config.root / str(config.dataset.get("directory", "data/local"))
    if bool(config.dataset.get("verify_checksums", True)):
        verify_fitness_files(directory)
    exercise, calories = read_raw_fitness_files(directory)
    raw = merge_fitness_tables(exercise, calories)
    classification = config.tasks.get("classification", {})
    return prepare_fitness_data(
        raw,
        random_state=int(config.split.get("random_state", 438)),
        validation_fraction=float(config.split.get("validation_fraction", 0.2)),
        test_fraction=float(config.split["test_fraction"]),
        round_to=float(classification.get("cutoff_rounding_kcal", 5.0)),
    )


class FitnessDatasetAdapter:
    """Template adapter that exposes the fitness data as a ``ProjectDataset``."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Return validated sessions with regression, classification, and
        unsupervised task declarations."""

        data = load_fitness_data(config)
        tasks: dict[str, TaskDefinition] = {}
        targets = {
            "regression": (TaskKind.REGRESSION, TARGET_COLUMN),
            "classification": (TaskKind.CLASSIFICATION, "Burn_Level"),
            "unsupervised": (TaskKind.UNSUPERVISED, None),
        }
        for key, (kind, target) in targets.items():
            if key not in config.tasks:
                continue
            tasks[key] = TaskDefinition(
                name=str(config.tasks[key]["name"]),
                kind=kind,
                feature_columns=FEATURE_COLUMNS,
                target_column=target,
                metric=str(config.tasks[key]["metric"]),
            )
        dataset = ProjectDataset(
            observations=data.frame,
            identifier=str(config.dataset["identifier"]),
            tasks=tasks,
            provenance=DatasetProvenance(
                name=str(config.dataset["name"]),
                source=str(config.dataset.get("source", "undocumented")),
                license=str(config.dataset.get("license", "undocumented")),
                observation_unit=str(config.dataset["observation_unit"]),
            ),
        )
        dataset.validate()
        return dataset


def burn_level_names(codes: np.ndarray) -> np.ndarray:
    """Translate integer burn levels (0, 1, 2) into readable names."""

    names = np.asarray(BURN_LEVEL_NAMES, dtype=object)
    return names[np.asarray(codes, dtype=int)]
