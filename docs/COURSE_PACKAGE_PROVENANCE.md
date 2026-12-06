# Course package provenance

## Reviewed dependency

- **Template:** Randy R. Davila's CMOR 438 / INDE 577 project template, MIT
  license (see `LICENSE`). This repository was created from it in its first
  commit (`9de4ba6`, "Initial commit", 2026-10-31).
- **Lockfile:** `uv.lock` pins every dependency. `uv sync --locked` fails if
  `pyproject.toml` and the lockfile disagree.
- **Python:** 3.12 (`.python-version`).

## Shared components used

From the template, unchanged:

- configuration loading (`config.py`) and data contracts (`contracts.py`);
- the artifact bundle (`artifacts/bundle.py`);
- the FastAPI service (`service/`);
- JSON logging (`monitoring/`);
- the reference experiments and comparison table (`experiments/supervised.py`,
  `evaluation/comparison.py`);
- the `BatchLinearRegressor` exemplar (`algorithms/linear.py`);
- the `examples/` notebooks and the guided template notebook (`notebooks/00-…`);
- the CI, release, and container workflows (extended, see below).

## Local extensions

| Extension | Why it lives in this repository |
|---|---|
| `data/fitness.py`, `data/splits.py`, `configs/fitness.toml`, `configs/fixture.toml` | Project-specific data boundary (pinned revision, hashes, merge validation, split) |
| `features.py`, `baselines.py` | Domain features (rate × time, burn-level cutoffs) and the published Keytel equation |
| `algorithms/student/*` | The course algorithms, implemented from scratch for this project |
| `evaluation/metrics.py`, `uncertainty.py`, `diagnostics.py` | Metrics, bootstrap intervals, subgroup errors, and permutation importance used by every notebook |
| `experiments/fitness.py`, `cli.py` (`download-data`, `train-fitness`) | Reproducible data download and promotion of the selected model |
| `paths.py`, `visualization.py` | Notebook support: repository-root discovery and a consistent chart style |
| `.github/workflows/quality.yml` | Adds a format check and the dataset download, so CI can execute the project notebooks |

## Reproducibility statement

From a clean clone:

```bash
uv sync --locked
uv run python scripts/setup_project.py
uv run dsm-project download-data
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
uv build
```

These commands rebuild the environment from the lockfile, download the dataset
at the pinned revision (checking hashes), and re-execute every notebook from a
clean kernel. They reproduce the reported numbers up to floating-point
differences between machines.
