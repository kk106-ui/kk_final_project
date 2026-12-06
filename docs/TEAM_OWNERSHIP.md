# Team ownership and integration

## Participants

- `kk106-ui`: sole author and maintainer.

## Shared core

This is an individual project, so every decision is mine. Two things are
shared with the course instead of owned here:

- the project template by Randy R. Davila (package skeleton, artifact and
  service contracts, CI workflows, `examples/` notebooks), used under its MIT
  license; and
- the course's case-study standard, which sets the structure of every notebook.

## Individual vertical slices

| Slice | Need it serves | Owned interfaces | Tests | Documentation |
|---|---|---|---|---|
| Data boundary | Reproducible, validated data without committing it | `data.fitness` (`download_fitness_data`, `verify_fitness_files`, `merge_fitness_tables`, `load_fitness_data`), `data.splits`, `features` | `test_fitness_data.py` | `DATASET_CARD.md`, notebook 01 |
| Algorithms | Course families implemented from scratch | `algorithms.student.*`, `algorithms.registry` | `test_linear_models.py`, `test_neighbors.py`, `test_trees_and_ensembles.py`, `test_neural_networks.py`, `test_unsupervised.py`, `test_student_contracts.py` | docstrings, notebooks 02–06 |
| Evaluation | Comparable evidence with uncertainty and slices | `evaluation.metrics`, `evaluation.uncertainty`, `evaluation.diagnostics`, `baselines` | `test_evaluation.py`, `test_baselines.py` | notebooks 01–06 |
| Product path | A served, traceable model | `experiments.fitness`, `dsm-project train-fitness`, the template's service | `test_artifact_and_service.py` | `MODEL_CARD.md`, `OPERATIONS.md`, notebook 05 |

## Integration and conflict history

**Where do the classification cutoffs come from?** The first plan was to
define low / medium / high from fixed round numbers or from all 15,000 rows.
Learning them from all rows would leak test-set calories into the label
definition. The resolved contract: `BurnLevelBinner` learns tertiles from the
**training** rows only, rounds them to 5 kcal for readability, and every
notebook, the dataset adapter, and the tests use that same fitted binner
(`FitnessData.binner`).

**Notebook paths vs test paths.** Notebooks opened in VS Code start in
`notebooks/`, but the notebook tests start in the repository root. Instead of
hard-coding `../configs/...`, which broke the template's own test, the
package provides `paths.find_project_root()`, and every notebook uses it.

## Maintenance responsibility

`kk106-ui` investigates defects in every component through final review.
Template-level issues (service, artifact contract, CI scaffolding) are
reported upstream to the course template.
