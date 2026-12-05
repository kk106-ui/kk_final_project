# Notebooks: the Smart Fitness Calorie Predictor case study

These six notebooks answer one governing question:

> **How accurately can we predict the calories someone burns in a workout from
> their body measurements and what a fitness tracker records during the
> session?**

Each notebook answers one part of that question, follows the nine-section
structure of the course's
[case-study standard](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md), and imports every
reusable piece (data loading, features, algorithms, metrics) from the
`dsm_project` package instead of defining it inline. Read them in order: each one
builds on what the previous one found.

| Notebook | Question it answers | Student algorithms (in `src/dsm_project/algorithms/student/`) | Main finding |
|---|---|---|---|
| [`01-data-question-and-baseline`](01-data-question-and-baseline.ipynb) | What exactly am I predicting, can this data support it, and what error must a model beat? | none (baselines: `dsm_project.baselines.keytel_calories`) | The published Keytel (2005) formula halves the "predict the mean" error (25.7 vs 52.6 kcal MAE) but is biased in opposite directions for women and men, along two razor-thin bands that suggest formula-generated labels. |
| [`02-linear-regression`](02-linear-regression.ipynb) | How far does a linear model get, and what rule produced the labels? | `linear_models.LinearRegression` (normal equation, gradient descent, ridge) | Raw inputs: 8.2 kcal. Adding duration × heart rate: 6.0 kcal. Keytel's rate × time structure: **0.25 kcal**, the rounding floor. The recovered coefficients show the labels are Keytel's equation with its weight terms divided by 2.2 (a pounds/kilograms mix-up). |
| [`03-classifying-burn-level`](03-classifying-burn-level.ipynb) | Can sessions be labelled low / medium / high burn? | `linear_models.LogisticRegression` (softmax), `neighbors.KNeighborsClassifier` | Direct classifiers reach macro-F1 ≈ 0.96 with no low ↔ high confusions, and their errors sit within a few kcal of a cutoff. Thresholding a good calorie model works better (≈ 0.997). |
| [`04-trees-and-ensembles`](04-trees-and-ensembles.ipynb) | Can models find the non-linear structure without being told? | `trees.DecisionTreeRegressor/Classifier`, `ensembles.RandomForestRegressor/Classifier`, `ensembles.GradientBoostingRegressor` | Boosting learns it to 0.80 kcal and ignores the two inputs the formula doesn't use, but all tree models go flat (silently wrong) for sessions longer than 30 minutes. |
| [`05-neural-network-and-model-selection`](05-neural-network-and-model-selection.ipynb) | Does a neural network help, and which model ships? | `neural_networks.MLPRegressor`, plus every earlier model | A tanh MLP is the best structure-agnostic model (0.34 ± 0.01 kcal). The selected model, Keytel-structure linear regression, scores **0.25 kcal MAE on the sealed test set**, uniformly across subgroups. It is promoted with explicit limits on real-world use. |
| [`06-workout-profiles-and-unusual-sessions`](06-workout-profiles-and-unusual-sessions.ipynb) | Without labels, what kinds of sessions exist, and which are unusual? | `decomposition.PCA`, `clustering.KMeans`, `clustering.DBSCAN` (+ `neighbors` for k-distances) | Three directions (intensity, body size, age) explain 94 % of the variance. There are no natural clusters, but stable four-profile summaries exist. DBSCAN noise flags unusual sessions, including every out-of-range one. |

`00-guided-case-study-template.ipynb` is the unchanged course template, kept so
the template's own tests keep passing.

## Running the notebooks

From the repository root:

```bash
uv sync --locked
uv run python scripts/setup_project.py      # installs the "DSM Project" Jupyter kernel
uv run dsm-project download-data            # pinned, hash-checked dataset -> data/local/
```

Then open a notebook in VS Code or Jupyter, choose the **DSM Project** kernel, and
run all cells. Each notebook also calls `download_fitness_data` in its first code
cell, which downloads the data only if a verified copy isn't already there. The
notebooks find the repository root on their own, so they run from either the
repository root or this folder. All six are executed from top to bottom by
`tests/test_notebooks.py`, both locally and in CI.

Saved outputs are kept in the committed notebooks so the figures and tables can
be read on GitHub without running anything.
