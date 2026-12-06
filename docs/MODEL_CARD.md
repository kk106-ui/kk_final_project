# Model card: Keytel-structure linear regression

## Model identity

- **Model name:** `student:keytel_structure_linear_regression`
- **Artifact:** `artifacts/fitness-calories/` (`model.joblib` + `metadata.json`),
  written by `uv run dsm-project --config configs/fitness.toml train-fitness`.
  The artifact isn't committed; it's rebuilt from source.
- **Source:** `dsm_project.experiments.fitness.final_calorie_model`, which is a
  scikit-learn `Pipeline` of `FunctionTransformer(features.keytel_features)`
  followed by the student `LinearRegression` (closed-form least squares).
- **Training-data identity:** Calorie Burnt 15k, revision
  `9dca55da9b358b69ec4b1473e586255ba5bca8d1`, hashes pinned in
  `data/fitness.py`, fitted on the 12,000 train + validation rows.
- **Configuration identity:** `configs/fitness.toml` (split seed 438, 60 / 20 / 20).
- **Package version:** `dsm-final-project` 0.1.0, environment locked by `uv.lock`.

## Intended use

- **Supported use:** a course demonstration of turning an analysis into a
  tested, served model. Given a finished session's seven inputs (`Age, Height,
  Weight, Duration, Heart_Rate, Body_Temp, Is_Male`), it estimates the
  calories as *this dataset defines them*. The low / medium / high burn level
  is derived from the estimate with the training-set cutoffs (50 and 115 kcal).
- **Population:** sessions inside the training ranges: 1–30 minutes,
  67–128 bpm, ages 20–79, BMI about 19–29.
- **Prohibited uses:** calorie advice to real people, diet or medical
  decisions, any use outside the ranges above, and any claim that the model
  measures metabolism.

## Training and selection

- **Preprocessing:** none learned from data. `keytel_features` deterministically
  builds eight columns, duration × (1, heart rate, weight, age), separately for
  women and men.
- **Candidates compared on validation:**

  | Candidate | Validation MAE (kcal) |
  |---|---|
  | training mean | 52.6 |
  | published Keytel formula | 25.7 |
  | linear (raw inputs) | 8.25 |
  | linear (+ interaction) | 6.04 |
  | decision tree | 3.86 |
  | random forest | 1.98 |
  | gradient boosting | 0.80 |
  | MLP (64, 32), tanh | 0.33 |
  | **Keytel-structure linear** | **0.25** |

  All candidates are preserved in notebooks 01–05.
- **Split boundaries:** train (9,000) for fitting, validation (3,000) for
  selection, test (3,000) sealed.
- **Selection rule (written before the test set was opened):** lowest
  validation MAE; within 0.1 kcal, prefer the simpler model; reject candidates
  with a known silent failure (for example flat extrapolation).
- **Uncertainty:** 95 % bootstrap intervals with 1,000 resamples
  (`evaluation.bootstrap_metric`).
- **Final test opened:** once, in notebook 05, by
  `train_final_calorie_model`.

## Evaluation

| Evidence | Value |
|---|---|
| Test MAE (3,000 sessions) | **0.253 kcal** (95 % CI 0.247–0.258) |
| Test RMSE | 0.290 kcal |
| Test residuals within ±0.5 kcal | 99.5 % |
| Burn level from predictions, test macro-F1 | 0.995 (95 % CI 0.992–0.997) |
| Negative predictions on test | 0 |
| Subgroup MAE (gender, four age bands, three BMI bands, three duration bands) | 0.245–0.263 kcal in every group |

The labels are rounded to whole kcal, so 0.25 kcal MAE is the floor any model
can reach. The learned coefficients match the published Keytel equation except
for the weight terms, which are 2.2 times smaller.

## Limitations and monitoring

- **Failure modes:**
  - The model reproduces the dataset's unit mix-up. Compared with the
    published equation, it predicts about 2.3 kcal/min less for a typical
    87 kg man and about 1 kcal/min more for a typical 63 kg woman.
  - It extrapolates linearly outside the training ranges with no warning.
- **Unsupported inputs:** sessions longer than 30 minutes, heart rate above
  128 bpm, BMI outside about 19–29. DBSCAN (notebook 06) flags these as
  unusual.
- **Drift risks:** a real user population would have longer and more intense
  sessions and a wider range of body sizes than this dataset.
- **Delayed outcomes:** true calories are never observed in normal use. Only a
  measured-energy study could check real accuracy.
- **Monitoring signals and thresholds:** see [OPERATIONS.md](OPERATIONS.md).
  Out-of-range inputs should be flagged on every request, and the share of
  flagged requests and the distribution of predictions tracked.
- **Rollback:** serve the previous bundle directory (bundles are immutable).
