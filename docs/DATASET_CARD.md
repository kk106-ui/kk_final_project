# Dataset card: Calorie Burnt 15k

## Identity and provenance

- **Dataset name:** Calorie Burnt 15k
- **Source owner:** Hugging Face user/organization `mnemoraorg`
  (<https://huggingface.co/datasets/mnemoraorg/calorie-burnt-15k>). The card
  doesn't name an original author or collection study. An identical table
  circulates as a Kaggle "calories burnt" dataset, but I couldn't verify where
  it was first published.
- **Retrieval method and date:** HTTPS download of the two raw files from the
  pinned revision, first retrieved 2026-10-31. The download is automated by
  `uv run dsm-project download-data` (`dsm_project.data.download_fitness_data`).
- **License or access agreement:** ECL-2.0, as declared in the Hugging Face
  dataset card's metadata. The data is public, no credentials are needed, and
  nothing is redistributed in this repository.
- **Immutable version and checksums:**
  - revision `9dca55da9b358b69ec4b1473e586255ba5bca8d1`;
  - `raw_exercise.csv` SHA-256 `06474179d32aba1f941bc528765886d44f424fbd39e56697cd6f4c5f67d46a56`;
  - `raw_calories.csv` SHA-256 `aaae7b1c1502cab499ef7b68ddc118d13596b47855968a142a6db1424eba13c9`.

  These values live in `src/dsm_project/data/fitness.py`. Loading fails if
  either file's hash differs.

## Observation and sampling

- **What does one row represent?** One exercise session by one person, with
  their profile and three session measurements, plus the calories burned.
- **What population or process produced the rows?** Undocumented. The values
  behave like a **synthetic** dataset (notebooks 01–02):
  - every person appears exactly once;
  - genders are split almost exactly 50 / 50;
  - body temperatures average about 40 °C;
  - `Calories` equals the Keytel et al. (2005) heart-rate equation with its
    weight coefficients divided by 2.2, rounded to whole kcal. A linear model
    with that structure fits the labels with a uniform ±0.5 kcal residual.
- **Which units repeat or depend on one another?** None. `User_ID` is unique,
  so a random split is also a split by person and no individual leaks across
  partitions.
- **Which boundaries matter?** There are no time, site, or batch fields. The
  only fixed boundary is the project split: 60 / 20 / 20 train / validation /
  test, seed 438 (9,000 / 3,000 / 3,000 rows), stored in the `Partition`
  column by `prepare_fitness_data`.

## Schema and measurement

| Column | Meaning | Unit / values | Available at prediction time? | Used as a model input? |
|---|---|---|---|---|
| `User_ID` | person identifier, unique per row | integer | yes | **no**, it's only an identifier |
| `Gender` | recorded gender | `male` / `female` | yes (profile) | as `Is_Male` (1 / 0) |
| `Age` | age | years, 20–79 | yes (profile) | yes |
| `Height` | height | cm, 123–222 | yes (profile) | yes |
| `Weight` | body mass | kg, 36–132 | yes (profile) | yes |
| `Duration` | session length | minutes, 1–30 (integers) | yes, once the session ends | yes |
| `Heart_Rate` | heart rate during or after the session | beats/min, 67–128 | yes, once the session ends | yes |
| `Body_Temp` | body temperature during or after the session | °C, 37.1–41.5 | yes, once the session ends | yes |
| `Calories` | energy expended in the session | kcal, 1–314 (integers) | **no**, this is the regression target | target |
| `Burn_Level` (derived) | 0 = low (< 50 kcal), 1 = medium, 2 = high (≥ 115 kcal) | class | **no**, this is the classification target | target |

- **Missing values:** none. The loader rejects missing or non-numeric values.
- **Leakage risks:** `Calories` and `Burn_Level` are targets. The burn-level
  cutoffs are learned from the **training** rows only. Heart rate and body
  temperature are post-session measurements, so they're legitimate for the
  intended "estimate after the workout" use, but not for predicting calories
  before a workout.
- **Validation at the boundary** (`merge_fitness_tables`): required columns,
  no duplicated or unmatched `User_ID`s, gender limited to male / female,
  numeric values only, and generous physical ranges (for example body
  temperature 34–43 °C, heart rate 30–230 bpm). The tests in
  `tests/test_fitness_data.py` exercise each rule.

## Data access and privacy

- **Committed:** nothing from the real dataset. `data/local/` is ignored by Git.
- **Fetched on demand:** the two raw CSVs, from the pinned revision, with
  hashes checked.
- **CI fixture:** `data/fixtures/fitness/` holds 240 **constructed** sessions
  produced by `scripts/make_fitness_fixture.py` (seed 2026). It has the same
  schema, random values, and calories from the published Keytel equation, so
  it contains no real or redistributed rows. `configs/fixture.toml` points the
  loader at it.
- **Personal data:** the rows have no names or contact details. `User_ID` is
  an arbitrary number and is never used as a feature.

## Representativeness and limitations

- **The labels aren't measurements.** Model errors on this dataset measure how
  well a formula is recovered, not real energy expenditure. The embedded unit
  mix-up makes labels lower than the published equation for heavier people
  with positive weight coefficients (men) and higher for women.
- **Narrow coverage:** sessions ≤ 30 minutes, heart rate ≤ 128 bpm (moderate
  intensity), BMI about 19–29, ages 20–79. Nothing in the data supports
  predictions for long or vigorous workouts, children, or people with
  underweight or obese BMI.
- **Implausible physiology:** a mean body temperature around 40 °C would be a
  fever-level core temperature.
- **Gender is binary** in the data. It's stored as recorded and used only as
  the `Is_Male` indicator that the generating formula needs.
- **Not evidence for:** any claim about individual metabolism, any population
  outside the covered ranges, or the accuracy of real fitness trackers.
