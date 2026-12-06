# Product contract: Smart Fitness Calorie Predictor

## Users and decisions

- **Intended user:** someone using a fitness app who has just finished a
  workout and wants an approximate calorie number, or a coarse label (low,
  medium, or high burn), for their own tracking.
- **Supported investigation:** how accurately calories can be predicted from
  profile data (age, gender, height, weight) and three session measurements
  (duration, heart rate, body temperature), and which modelling choices matter.
- **Decisions the product must not automate:** diet, medication, or medical
  decisions, and any judgment about a person's health or fitness.

## Dataset suite

One dataset: **Calorie Burnt 15k** (Hugging Face `mnemoraorg/calorie-burnt-15k`,
revision `9dca55da9b358b69ec4b1473e586255ba5bca8d1`, ECL-2.0 as declared).

- One row is one session by one person (15,000 rows, one per person).
- There's no time boundary.
- All inputs are available once a session ends.
- Targets: `Calories` (regression), and a derived `Burn_Level` (classification).
- Unsupervised question: session profiles and unusual sessions.
- Known limits: the labels appear to be formula-generated, and coverage is
  narrow.

See the [dataset card](DATASET_CARD.md).

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | Predict calories | Yes | Calories are linear in *engineered* rate × time features. The closed form and gradient descent show conditioning effects. | Notebook 02; `tests/test_linear_models.py` |
| Logistic regression | Predict burn level | Yes | Softmax gives calibrated class probabilities with linear boundaries in the raw inputs. | Notebook 03; `tests/test_linear_models.py` |
| Nearest neighbors | Predict burn level; k-distances for DBSCAN | Yes | A non-parametric similarity method for curved class borders. Its distances set DBSCAN's ε. | Notebooks 03, 06; `tests/test_neighbors.py` |
| Support vector machines and kernels | — | **Excluded** | The question is already covered by a linear model (formula recovery) and by a smooth non-linear learner (MLP). Neither the course rubric nor the question needs a kernel method, and a kernel SVR would add a solver without answering anything new. The template's reference SVM remains available for comparison. | — |
| Decision trees | Predict calories and burn level | Yes | Piecewise-constant interactions without feature engineering. Tests whether structure can be learned. | Notebook 04; `tests/test_trees_and_ensembles.py` |
| Ensembles | Predict calories and burn level | Yes (random forest, gradient boosting) | Bagging reduces variance (with an OOB estimate). Boosting reduces bias. | Notebook 04; `tests/test_trees_and_ensembles.py` |
| Neural networks | Predict calories | Yes | Smooth universal approximator (tanh). Best model that isn't given the formula's structure. | Notebook 05; `tests/test_neural_networks.py` |
| Clustering | Session profiles; unusual sessions | Yes (K-means, DBSCAN) | Partition summary with stability check. Density-based noise as an out-of-distribution flag. | Notebook 06; `tests/test_unsupervised.py` |
| Dimensionality reduction | Structure of the inputs | Yes (PCA) | Shows that six inputs vary along three directions, which explains coefficient instability. | Notebook 06; `tests/test_unsupervised.py` |

## Evaluation contract

- **Roles:**
  - train (60 %, 9,000) fits parameters;
  - validation (20 %, 3,000) compares models and sets hyperparameters;
  - test (20 %, 3,000) is opened once for the selected model.

  Split seed 438, fixed in `configs/fitness.toml`.
- **Metrics:**
  - regression: MAE in kcal (primary) and RMSE;
  - classification: macro-F1 (primary), accuracy, and log-loss;
  - unsupervised: silhouette, seed stability (ARI), and noise fraction.
- **Uncertainty:** 95 % bootstrap intervals, plus paired bootstrap
  differences when comparing two models.
- **Baselines:** training mean or majority class, and the published Keytel
  (2005) equation.
- **Selection rule:** lowest validation MAE; within 0.1 kcal, prefer the
  simpler model; reject silent failures.
- **Slices:** gender, age bands, BMI bands, and duration bands. Burn-level
  errors are also analysed by distance to the cutoffs.
- **Failure thresholds:** a candidate is rejected if it is biased in one
  direction for a subgroup, predicts negative calories, or extrapolates flat
  inside realistic use.

## System interfaces

- **Data boundary:** `dsm-project download-data` (pinned revision and
  hashes), then `load_fitness_data(config)`.
- **Training command:** `dsm-project --config configs/fitness.toml train-fitness`.
- **Artifact:** `artifacts/fitness-calories/model.joblib` plus `metadata.json`
  (model name, test MAE, row counts, feature order, provenance).
- **Prediction API:** `dsm-project serve --artifact artifacts/fitness-calories`.
  `POST /predict` takes rows of seven numbers in the order `Age, Height,
  Weight, Duration, Heart_Rate, Body_Temp, Is_Male`. `/health` and `/model`
  report the artifact's identity.
- **Logs:** JSON logs with a request ID, the model name, and the row count
  (`dsm_project.monitoring`).
- **Rollback:** serve the previous bundle directory.

## Responsible-use boundary

- **Privacy:** requests contain no identifiers, and logs record no raw inputs.
- **Fairness:** compared with the published equation, the training labels
  favour women and disfavour men. The model inherits that bias, and this
  dataset's metrics can't reveal it.
- **Uncertainty:** the 0.25 kcal test error describes agreement with
  formula-generated labels, not real-world accuracy.
- **Human oversight:** this is for display and self-tracking only, never for
  automated decisions.
- **What success doesn't prove:** that calories can be predicted this well for
  real people, or that any input *causes* calorie expenditure.
