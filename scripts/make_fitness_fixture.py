"""Create the small, constructed fitness fixture used by CI tests.

The fixture copies the *schema* of the Calorie Burnt 15k files, not its rows.
Values are drawn at random and the calories come from the published Keytel et
al. (2005) heart-rate equation, so the fixture contains no real observations
and can be committed safely. Run from the repository root:

    uv run python scripts/make_fitness_fixture.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.baselines import keytel_calories

ROWS = 240
SEED = 2026
OUTPUT = Path("data/fixtures/fitness")


def main() -> None:
    rng = np.random.default_rng(SEED)
    male = rng.random(ROWS) < 0.5
    age = rng.integers(20, 80, size=ROWS)
    height = np.round(np.where(male, 180, 166) + rng.normal(0, 8, ROWS))
    weight = np.round(np.where(male, 83, 63) + rng.normal(0, 7, ROWS))
    duration = rng.integers(1, 31, size=ROWS).astype(float)
    heart_rate = np.round(75 + 1.1 * duration + rng.normal(0, 6, ROWS))
    body_temp = np.round(37.0 + 0.12 * duration + rng.normal(0, 0.3, ROWS), 1)
    calories = np.round(keytel_calories(male, age, weight, heart_rate, duration))
    ids = 30_000_000 + rng.choice(1_000_000, size=ROWS, replace=False)

    exercise = pd.DataFrame(
        {
            "User_ID": ids,
            "Gender": np.where(male, "male", "female"),
            "Age": age,
            "Height": height,
            "Weight": weight,
            "Duration": duration,
            "Heart_Rate": heart_rate,
            "Body_Temp": body_temp,
        }
    )
    # Shuffle the calorie table so the merge is genuinely tested.
    calorie_table = pd.DataFrame({"User_ID": ids, "Calories": calories}).sample(
        frac=1.0, random_state=SEED
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    exercise.to_csv(OUTPUT / "raw_exercise.csv", index=False)
    calorie_table.to_csv(OUTPUT / "raw_calories.csv", index=False)
    print(f"Wrote {ROWS} constructed sessions to {OUTPUT}")


if __name__ == "__main__":
    main()
