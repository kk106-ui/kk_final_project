"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student import (
    DBSCAN,
    PCA,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    KMeans,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LinearRegression,
    LogisticRegression,
    MLPClassifier,
    MLPRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

EstimatorFactory = Callable[..., Any]

# Stable names used in configuration, notebooks, and model metadata. The
# course-provided BatchLinearRegressor exemplar stays registered so the
# untouched guided template keeps running; every other entry is implemented in
# ``dsm_project.algorithms.student``. Trusted-library references never belong
# in this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "linear_regression": LinearRegression,
    "logistic_regression": LogisticRegression,
    "knn_regressor": KNeighborsRegressor,
    "knn_classifier": KNeighborsClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
    "decision_tree_classifier": DecisionTreeClassifier,
    "random_forest_regressor": RandomForestRegressor,
    "random_forest_classifier": RandomForestClassifier,
    "gradient_boosting_regressor": GradientBoostingRegressor,
    "mlp_regressor": MLPRegressor,
    "mlp_classifier": MLPClassifier,
    "pca": PCA,
    "kmeans": KMeans,
    "dbscan": DBSCAN,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
