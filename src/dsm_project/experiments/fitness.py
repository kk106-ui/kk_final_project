"""Train, evaluate, and package the calorie model chosen in notebook 05.

The choice itself is made and justified in
``notebooks/05-neural-network-and-model-selection.ipynb``: on the validation
rows, a least-squares model on the Keytel rate-x-time design had the lowest
error and is also the simplest candidate. This module turns that decision into
a repeatable command (``dsm-project train-fitness``) so the promoted artifact
does not depend on notebook state.
"""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from dsm_project.algorithms.student import LinearRegression
from dsm_project.config import ProjectConfig
from dsm_project.data import load_fitness_data
from dsm_project.evaluation.metrics import mean_absolute_error
from dsm_project.experiments.supervised import ExperimentResult
from dsm_project.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    feature_matrix,
    keytel_features,
)

FINAL_MODEL_NAME = "student:keytel_structure_linear_regression"


def final_calorie_model() -> Pipeline:
    """Return the unfitted model promoted in notebook 05.

    The pipeline expands the seven raw inputs into the eight gender-specific
    rate x time columns of :func:`dsm_project.features.keytel_features` and
    fits the student :class:`LinearRegression` (closed-form least squares).
    """

    return make_pipeline(
        FunctionTransformer(keytel_features),
        LinearRegression(solver="normal_equation"),
    )


def train_final_calorie_model(config: ProjectConfig) -> ExperimentResult:
    """Fit on train + validation and score once on the sealed test rows.

    Parameters
    ----------
    config : ProjectConfig
        Project configuration naming the data directory and split.

    Returns
    -------
    ExperimentResult
        The fitted pipeline, its test mean absolute error in kcal, and the
        test rows and predictions for diagnostics. ``feature_names`` lists the
        seven raw inputs the service must receive, in order.
    """

    data = load_fitness_data(config)
    development = data.split.development
    test = data.split.test
    model = final_calorie_model().fit(
        feature_matrix(development), development[TARGET_COLUMN].to_numpy()
    )
    test_features = feature_matrix(test)
    observed = test[TARGET_COLUMN].to_numpy()
    predictions = model.predict(test_features)
    return ExperimentResult(
        model_name=FINAL_MODEL_NAME,
        task_name="regression",
        metric_name="mean_absolute_error_kcal",
        metric_value=mean_absolute_error(observed, predictions),
        train_rows=len(development),
        test_rows=len(test),
        feature_names=FEATURE_COLUMNS,
        estimator=model,
        holdout_features=pd.DataFrame(test_features),
        observed=observed,
        predictions=predictions,
    )
