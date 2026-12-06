# Smart Fitness Calorie Predictor

**Final project for CMOR 438 / INDE 577 (Data Science and Machine Learning, Rice University).**

How accurately can we predict the calories someone burns in a workout from
their body measurements and what a fitness tracker records during the session?
This repository answers that question with ten machine-learning algorithms that
I implemented from scratch, six case-study notebooks, a tested Python package,
and a small prediction API.

The short version of the answer:

- A published physiology equation (Keytel et al., 2005) is off by about
  **26 kcal** on average, compared with about 53 kcal for always guessing the
  mean.
- Models learned from the data do much better. The best general-purpose model,
  a neural network, gets to **0.34 kcal**.
- A linear model with the right structure reaches **0.25 kcal on the sealed test
  set**. That is exactly the error caused by the labels being rounded to whole
  numbers.
- The near-perfect fit turned out to be the most important finding: the
  dataset's `Calories` column is the Keytel equation with its weight
  coefficients divided by 2.2 (a pounds-vs-kilograms mix-up), rounded to whole
  kcal. So the models recover a formula, **not real human physiology**.
  [Limitations](#limitations-and-responsible-use) explains what that means for
  using the work.

## Results at a glance

Validation mean absolute error (MAE) in kcal, all fitted on the same 9,000
training sessions (lower is better):

| Model | Package class | MAE (kcal) |
|---|---|---|
| Always predict the training mean | (baseline) | 52.6 |
| Published Keytel (2005) formula | `baselines.keytel_calories` | 25.7 |
| Linear regression, raw inputs | `LinearRegression` | 8.25 |
| Linear regression + duration × heart rate | `LinearRegression` | 6.04 |
| Decision tree (depth 12) | `DecisionTreeRegressor` | 3.86 |
| Random forest (60 trees) | `RandomForestRegressor` | 1.98 |
| Gradient boosting | `GradientBoostingRegressor` | 0.80 |
| Neural network (64, 32), tanh | `MLPRegressor` | 0.33 |
| **Linear regression on Keytel's rate × time structure** (selected) | `LinearRegression` + `features.keytel_features` | **0.25** |

The selected model was then refitted on train + validation and scored **once**
on the 3,000 sealed test sessions: **MAE 0.253 kcal (95 % CI 0.247–0.258)**.
Low / medium / high burn labels derived from its predictions reach a test
macro-F1 of **0.995**.

## The notebooks

Each notebook answers one part of the question and follows the course's
nine-section [case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md).

| Notebook | Question | Algorithms used (all from `src/`) |
|---|---|---|
| [01 · Question, data, and baselines](notebooks/01-data-question-and-baseline.ipynb) | What am I predicting, can the data support it, and what is the error to beat? | baselines only |
| [02 · Linear regression](notebooks/02-linear-regression.ipynb) | How far does a linear model get, and what rule produced the labels? | linear regression (normal equation, gradient descent, ridge) |
| [03 · Classifying burn level](notebooks/03-classifying-burn-level.ipynb) | Can sessions be labelled low / medium / high? | logistic regression (softmax), k-nearest neighbours |
| [04 · Trees and ensembles](notebooks/04-trees-and-ensembles.ipynb) | Can flexible models find the structure without being told? | decision tree, random forest, gradient boosting |
| [05 · Neural network and model selection](notebooks/05-neural-network-and-model-selection.ipynb) | Does a neural network help, and which model ships? | multilayer perceptron, plus every model above |
| [06 · Workout profiles and unusual sessions](notebooks/06-workout-profiles-and-unusual-sessions.ipynb) | Without labels, what kinds of sessions exist and which are unusual? | PCA, k-means, DBSCAN |

[`notebooks/README.md`](notebooks/README.md) has the main finding of each one.

## Quick start

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/).
Run everything from the repository root:

```bash
git clone https://github.com/kk106-ui/kk_final_project.git
cd kk_final_project
uv sync --locked                          # exact locked environment in .venv
uv run python scripts/setup_project.py    # checks imports, installs the "DSM Project" kernel
uv run dsm-project download-data          # downloads and hash-checks the dataset into data/local/
```

**Run the checks** (the same commands CI runs):

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
```

The full test suite executes all notebooks from a clean kernel, so it takes a
few minutes. To run only the fast unit tests:

```bash
uv run pytest -q --ignore=tests/test_notebooks.py
```

**Open the notebooks** in VS Code or Jupyter and choose the **DSM Project**
kernel. They work whether the kernel starts in the repository root or in
`notebooks/`.

**Train and serve the selected model:**

```bash
uv run dsm-project --config configs/fitness.toml train-fitness
uv run dsm-project serve --artifact artifacts/fitness-calories
```

Then send a session (features in the order `Age, Height, Weight, Duration,
Heart_Rate, Body_Temp, Is_Male`) to the API:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"rows": [[30, 175, 75, 20, 100, 40.2, 1]]}'
```

`GET /health`, `GET /model` (artifact metadata), and `GET /docs` (interactive
API documentation) are also available.

**Use the algorithms directly.** Every estimator follows the scikit-learn
interface, so it works with `Pipeline`, `clone`, and `get_params`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student import GradientBoostingRegressor, KMeans

model = make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=500, random_state=0))
model.fit(X_train, y_train)
predictions = model.predict(X_test)

profiles = KMeans(n_clusters=4, random_state=0).fit(X_scaled).labels_
```

## Data

| | |
|---|---|
| **Dataset** | [Calorie Burnt 15k](https://huggingface.co/datasets/mnemoraorg/calorie-burnt-15k) on Hugging Face |
| **Pinned revision** | `9dca55da9b358b69ec4b1473e586255ba5bca8d1` (first retrieved 2026-10-31) |
| **Files** | `raw_exercise.csv` (age, gender, height, weight, duration, heart rate, body temperature) and `raw_calories.csv` (calories), joined on `User_ID` |
| **Size** | 15,000 sessions, one per person |
| **License** | ECL-2.0, as declared on the Hugging Face dataset card |
| **Original source** | Not documented on the card. The same table circulates as a Kaggle "calories burnt" dataset. The evidence in notebooks 01–02 indicates the data is synthetic. |

The raw data is **not committed**. `uv run dsm-project download-data` (or
`download_fitness_data` in Python) downloads the two files from the pinned
revision and checks their SHA-256 hashes. The loader then refuses any file
whose hash doesn't match, so every run sees exactly the same data. The loader
also validates the merge: no duplicated or unmatched IDs, no missing values,
known gender codes, and physically plausible ranges.

The 60 / 20 / 20 train / validation / test split is fixed by seed 438 and stored
with the data. Low / medium / high cutoffs (50 and 115 kcal) are learned from
training rows only. The test set was opened once, in notebook 05.

CI tests use a small **constructed** fixture under `data/fixtures/fitness/`:
240 made-up sessions generated by `scripts/make_fitness_fixture.py` from the
published equation. It contains no rows of the real dataset.

Full details are in the [dataset card](docs/DATASET_CARD.md).

## What's in the package

```text
src/dsm_project/
├── algorithms/student/        # my implementations (no scikit-learn estimators inside)
│   ├── linear_models/         # LinearRegression, LogisticRegression (softmax)
│   ├── neighbors/             # KNeighborsRegressor, KNeighborsClassifier
│   ├── trees/                 # DecisionTreeRegressor, DecisionTreeClassifier (CART)
│   ├── ensembles/             # RandomForestRegressor/Classifier, GradientBoostingRegressor
│   ├── neural_networks/       # MLPRegressor, MLPClassifier (backprop, Adam/SGD)
│   ├── decomposition/         # PCA (SVD)
│   ├── clustering/            # KMeans (k-means++), DBSCAN
│   └── _validation.py         # shared input checks and NotFittedError
├── data/fitness.py            # pinned download, hash check, merge + validation, split, adapter
├── data/splits.py             # seeded train/validation/test split
├── features.py                # feature matrix, interaction, Keytel design, burn-level cutoffs
├── baselines.py               # Keytel et al. (2005) equation
├── evaluation/                # metrics, bootstrap intervals, subgroup errors, permutation importance
├── experiments/fitness.py     # trains/tests the selected model (dsm-project train-fitness)
├── visualization.py           # shared plot style and colour palette
├── paths.py                   # finds the repository root from any working directory
├── artifacts/, service/, monitoring/, cli.py   # model bundle, FastAPI service, logging, CLI
```

All the estimators are registered in
[`algorithms/registry.py`](src/dsm_project/algorithms/registry.py). They have
NumPy-style docstrings with the math, type hints, input validation, explicit
fitted attributes, and seeded randomness. scikit-learn is used only for
`BaseEstimator` plumbing (parameters, cloning, pipelines) and as a reference
in tests and notebooks.

| Algorithm family | Classes | Tests |
|---|---|---|
| Linear regression | `LinearRegression` | `tests/test_linear_models.py` |
| Logistic regression | `LogisticRegression` | `tests/test_linear_models.py` |
| k-nearest neighbours | `KNeighborsRegressor`, `KNeighborsClassifier` | `tests/test_neighbors.py` |
| Decision trees | `DecisionTreeRegressor`, `DecisionTreeClassifier` | `tests/test_trees_and_ensembles.py` |
| Random forest | `RandomForestRegressor`, `RandomForestClassifier` | `tests/test_trees_and_ensembles.py` |
| Gradient boosting | `GradientBoostingRegressor` | `tests/test_trees_and_ensembles.py` |
| Neural networks | `MLPRegressor`, `MLPClassifier` | `tests/test_neural_networks.py` |
| PCA | `PCA` | `tests/test_unsupervised.py` |
| k-means | `KMeans` | `tests/test_unsupervised.py` |
| DBSCAN | `DBSCAN` | `tests/test_unsupervised.py` |
| Shared contract (every estimator) | | `tests/test_student_contracts.py` |

The tests cover hand-computable and analytic cases, agreement with
scikit-learn, invalid inputs and hyperparameters, use before fitting, output
shapes, and reproducibility under a seed. Further tests cover the data
pipeline (`tests/test_fitness_data.py`), metrics and intervals
(`tests/test_evaluation.py`), the baseline formula (`tests/test_baselines.py`),
the model bundle and API (`tests/test_artifact_and_service.py`), and notebook
structure and execution (`tests/test_notebooks.py`).

## Continuous integration

[`.github/workflows/quality.yml`](.github/workflows/quality.yml) runs on every
push to `main` and every pull request:

1. clean install from the lockfile (`uv sync --locked`);
2. lint and format checks;
3. download of the pinned dataset with hash verification;
4. package build;
5. the full test suite, including executing every notebook;
6. an end-to-end smoke test of the API.

No secrets are needed, because the dataset is public.

## Limitations and responsible use

- **The labels are a formula, not measurements.** Notebook 02 shows that
  `Calories` is the Keytel (2005) equation with its weight terms divided by
  2.2, rounded to integers. The 0.25 kcal test error means the formula was
  recovered. It does **not** mean anyone's real energy use can be predicted
  that well. Compared with the published equation, the dataset (and any
  model trained on it) gives men lower and women higher calorie burns.
- **Narrow coverage.** Sessions last 1–30 minutes, heart rate never exceeds
  128 bpm, and BMI ranges from about 19 to 29. Tree models silently predict
  the 30-minute value for longer sessions (notebook 04), and DBSCAN flags
  such inputs as unusual (notebook 06).
- **Unknown provenance.** The dataset card doesn't say how the data was made,
  and body temperatures around 40 °C aren't realistic.
- **Not for real users.** The served model is a demonstration of the full
  workflow. A real app should use the published equation, or better, be
  refitted on measured energy expenditure.

The [model card](docs/MODEL_CARD.md) and
[product contract](docs/PRODUCT_CONTRACT.md) cover this in more detail.

## More documentation

- [Product contract](docs/PRODUCT_CONTRACT.md): user, decisions, task–algorithm matrix, evaluation rule
- [Dataset card](docs/DATASET_CARD.md): provenance, schema, splits, limitations
- [Model card](docs/MODEL_CARD.md): the selected model, its evaluation, and its limits
- [Operations](docs/OPERATIONS.md): how the artifact is built, served, monitored, and rolled back
- [Project scope decision](docs/decisions/0001-project-scope.md)

## Credits

This repository is built on the course project template by Randy R. Davila
(MIT license; see [`LICENSE`](LICENSE)). The template supplied the package
skeleton, configuration and artifact contracts, FastAPI service, CI workflows,
the `BatchLinearRegressor` exemplar in `algorithms/linear.py`, and the
`examples/` reference notebooks. The fitness data pipeline, every algorithm in
`algorithms/student/`, the evaluation tools, tests, notebooks, and
documentation were written for this project.

Keytel, L. R., et al. (2005). Prediction of
energy expenditure from heart rate monitoring during submaximal exercise.
*Journal of Sports Sciences*, 23(3), 289–297.
https://doi.org/10.1080/02640410470001730089
