# ADR 0001: Project scope

- Status: accepted
- Date: 2026-10-31 (revised 2026-12-05 after the label-generation finding)

## Context

The final project needs one coherent question, a lawful public dataset, and
room for the course's algorithm families (linear and logistic regression,
k-nearest neighbours, decision trees, random forests, another ensemble,
neural networks, PCA, k-means, DBSCAN). I wanted a question a regular person
cares about. Fitness apps show calorie estimates without saying how they're
computed. The Calorie Burnt 15k dataset is public, small enough for CI, and
has a numeric target that can also be turned into ordered classes.

## Decision

- **Question:** how accurately can calories burned in a workout be predicted
  from profile and session measurements, and which modelling choices matter?
- **Tasks:**
  - regression of calories (primary metric MAE);
  - classification of training-tertile burn levels (macro-F1);
  - unsupervised profiles and unusual-session detection.
- **Data boundary:** the raw files are downloaded from a pinned Hugging Face
  revision with SHA-256 checks and are never committed. CI uses a constructed
  fixture.
- **Evaluation:** one seeded 60 / 20 / 20 split shared by every notebook. The
  test set is opened once, for the selected model.
- **Product:** the selected model is packaged with `dsm-project train-fitness`
  and served by the template's API, with the explicit limitation that it is
  not for real users.

## Alternatives considered

- **Several datasets, one per algorithm family.** Rejected: the course asks
  for a single coherent story, and comparing models on the same rows is the
  point.
- **Keeping the template's wine dataset.** Rejected: there's no real user or
  decision.
- **Committing the CSVs for convenience.** Rejected: pinned download plus
  hash checks gives the same reproducibility without redistributing the
  data.
- **Dropping the dataset after discovering the labels are a formula.**
  Rejected: the discovery is itself the most useful result. It shows why
  near-perfect metrics deserve suspicion, and it turns the later notebooks
  into a clean test of whether general-purpose models can recover a known
  structure.

## Consequences

- **Benefit:** every algorithm is compared on identical rows with
  uncertainty, and the product path is fully reproducible from a clean
  checkout.
- **Cost:** the headline accuracy can't be read as real-world accuracy,
  which every notebook and the model card have to say plainly.
- **Revisit if:** a dataset with **measured** energy expenditure becomes
  available. The adapter, notebooks, and selection rule could be re-run on
  it, and the published Keytel equation would become a real baseline instead
  of a near-copy of the labels.
