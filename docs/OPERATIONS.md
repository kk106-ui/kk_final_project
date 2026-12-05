# Operations and incident response

## Service objectives

The service is a single-process FastAPI demonstration
(`dsm-project serve --artifact artifacts/fitness-calories`). Reasonable
objectives for it:

- **Availability:** `/health` returns 200 whenever the process is up. The
  container health check polls it every 10 s.
- **Latency:** a prediction is a fixed 8-column linear map, so a request with
  ≤ 1,000 rows (the API's limit) should complete well under 100 ms.
- **Freshness:** the model only changes when a new bundle is built from a
  tagged commit. There's no online learning.
- **Model quality:** on in-range inputs, predictions should match the
  training labels to within about 0.25 kcal MAE (see the
  [model card](MODEL_CARD.md)). Real-world accuracy is unknown.

## Logs and metrics

- **Logged per request** (`dsm_project.monitoring`, JSON lines): request ID,
  model name, and row count. Validation failures return HTTP 422 with no
  stack trace.
- **Not logged:** raw input rows. They describe a person's body and workout,
  so only aggregates should be recorded.
- **Metrics to track:**
  - the share of requests with any input outside the training ranges
    (duration outside 1–30 min, heart rate outside 67–128 bpm, BMI outside
    about 19–29);
  - the distribution of predicted calories (median and 95th percentile);
  - the share of predicted low / medium / high levels;
  - error and latency counts.

## Alerts and diagnosis

| Signal | Threshold | First diagnostic step | Likely hypotheses |
|---|---|---|---|
| Out-of-range input share | > 5 % of requests in a day (training data: 0 %) | Group the flagged requests by which input is out of range | Real users do longer or harder workouts than the dataset covers; a client sends wrong units (for example pounds or Fahrenheit) |
| Predicted-calorie median shifts | > 25 % change from the training median (79 kcal) week over week | Compare input distributions with the training data | Population drift; a unit bug in a client |
| Negative predictions | any | Inspect the request's inputs | Inputs far outside the training range (the linear model extrapolates) |
| HTTP 422 rate | > 1 % | Check the client's feature order and count | Client or schema mismatch after a model change |

The owner for all alerts is the repository maintainer (see
[TEAM_OWNERSHIP.md](TEAM_OWNERSHIP.md)).

## Deployment and rollback

1. **Promotion evidence:** CI passes on the commit (lint, format, tests, all
   notebooks executed), and notebook 05 records the validation comparison and
   the single test evaluation.
2. **Build the immutable artifact:**
   `uv run dsm-project --config configs/fitness.toml train-fitness --output artifacts/fitness-calories-<version>`.
   The command prints the test MAE, and `metadata.json` records it along with
   the data revision and the feature order.
3. **Deploy:**
   `uv run dsm-project serve --artifact artifacts/fitness-calories-<version>`.
4. **Health check:** `GET /health` returns the model name, and `GET /model`
   should show the expected `created_at` and `metric_value`.
5. **Rollback:** stop the process and serve the previous
   `artifacts/fitness-calories-<previous-version>` directory. The request
   schema (seven inputs, fixed order) is part of the artifact's metadata,
   so a rollback is safe as long as the feature list hasn't changed.

## Incident record

**Exercised failure: an upstream data file changes or is corrupted.**

- **Timeline:** exercised by
  `tests/test_fitness_data.py::test_checksum_verification_detects_changed_files`,
  which first removes both raw files and then replaces them with modified
  bytes, and by `test_download_uses_pinned_urls_and_rejects_bad_bytes`, which
  simulates a download that returns the wrong content.
- **Competing hypotheses:** the upstream dataset was revised, the download
  was interrupted, or the file was edited by hand.
- **Evidence:** `verify_fitness_files` compares SHA-256 hashes with the
  pinned values and raises an error naming the file and both hash prefixes.
  `download_fitness_data` writes to a temporary file and only renames it
  after the hash matches, so an interrupted download can't leave a valid-
  looking CSV behind.
- **Mitigation:** delete the bad file and run
  `uv run dsm-project download-data`, which fetches the **pinned** revision
  again regardless of newer upstream versions.
- **Recovery check:** the loader succeeds, and the notebooks reproduce the
  same split sizes (9,000 / 3,000 / 3,000) and cutoffs (50 / 115 kcal).
- **Follow-up:** moving to a newer revision is a deliberate change: update the
  revision and hashes in `data/fitness.py`, re-run every notebook, and record
  the change in a pull request.
