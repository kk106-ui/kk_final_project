"""Interface contracts that every student estimator must honour.

These tests run the same checks over all ten algorithm families: use before
fit, malformed input, wrong column counts, invalid hyperparameters, output
shapes, reproducibility, and compatibility with scikit-learn pipelines.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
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
    NotFittedError,
    RandomForestClassifier,
    RandomForestRegressor,
)

RNG = np.random.default_rng(438)
X = RNG.normal(size=(60, 3))
Y_REG = X @ np.array([1.5, -2.0, 0.5]) + 3.0 + RNG.normal(scale=0.1, size=60)
Y_CLF = np.digitize(X[:, 0] + X[:, 1], [-0.7, 0.7])  # three classes 0, 1, 2

REGRESSORS = [
    LinearRegression(),
    LinearRegression(solver="gradient_descent", learning_rate=0.1),
    KNeighborsRegressor(n_neighbors=3),
    DecisionTreeRegressor(max_depth=3),
    RandomForestRegressor(n_estimators=5, random_state=0),
    GradientBoostingRegressor(n_estimators=10, random_state=0),
    MLPRegressor(hidden_layer_sizes=(8,), max_epochs=20, random_state=0),
]
CLASSIFIERS = [
    LogisticRegression(max_iter=300),
    KNeighborsClassifier(n_neighbors=3),
    DecisionTreeClassifier(max_depth=3),
    RandomForestClassifier(n_estimators=5, random_state=0),
    MLPClassifier(hidden_layer_sizes=(8,), max_epochs=20, random_state=0),
]
SUPERVISED = [(model, Y_REG) for model in REGRESSORS] + [
    (model, Y_CLF) for model in CLASSIFIERS
]
RANDOMISED = [
    (RandomForestRegressor(n_estimators=5, max_features=0.5), Y_REG),
    (GradientBoostingRegressor(n_estimators=10, subsample=0.7), Y_REG),
    (MLPRegressor(hidden_layer_sizes=(8,), max_epochs=10), Y_REG),
    (RandomForestClassifier(n_estimators=5), Y_CLF),
    (MLPClassifier(hidden_layer_sizes=(8,), max_epochs=10), Y_CLF),
]


def _name(model: object) -> str:
    return type(model).__name__


@pytest.mark.parametrize(("model", "y"), SUPERVISED, ids=lambda v: _name(v))
def test_supervised_predict_before_fit_raises(model, y) -> None:
    with pytest.raises(NotFittedError, match="not fitted"):
        clone(model).predict(X)


@pytest.mark.parametrize("model", [PCA(2), KMeans(2, n_init=1), DBSCAN()], ids=_name)
def test_unsupervised_use_before_fit_raises(model) -> None:
    method = model.transform if hasattr(model, "transform") else model.predict
    with pytest.raises(NotFittedError):
        method(X)


@pytest.mark.parametrize(("model", "y"), SUPERVISED, ids=lambda v: _name(v))
def test_supervised_output_shapes_and_types(model, y) -> None:
    fitted = clone(model).fit(X, y)
    predictions = fitted.predict(X[:7])
    assert predictions.shape == (7,)
    assert fitted.n_features_in_ == 3
    if hasattr(fitted, "predict_proba"):
        probabilities = fitted.predict_proba(X[:7])
        assert probabilities.shape == (7, 3)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        assert set(np.unique(predictions)) <= set(fitted.classes_)
    else:
        assert np.isfinite(predictions).all()


@pytest.mark.parametrize(("model", "y"), SUPERVISED, ids=lambda v: _name(v))
def test_rejects_malformed_inputs(model, y) -> None:
    estimator = clone(model)
    with pytest.raises(ValueError, match="two-dimensional"):
        estimator.fit(X[:, 0], y)
    with pytest.raises(ValueError, match="rows"):
        estimator.fit(X, y[:-1])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        estimator.fit(bad, y)
    estimator.fit(X, y)
    with pytest.raises(ValueError, match="features"):
        estimator.predict(X[:, :2])


@pytest.mark.parametrize(
    ("model", "parameters"),
    [
        (LinearRegression(), {"solver": "magic"}),
        (LinearRegression(), {"alpha": -1.0}),
        (LogisticRegression(), {"learning_rate": 0.0}),
        (KNeighborsRegressor(), {"n_neighbors": 0}),
        (KNeighborsClassifier(), {"weights": "votes"}),
        (DecisionTreeRegressor(), {"min_samples_leaf": 0}),
        (DecisionTreeClassifier(), {"criterion": "squared_error"}),
        (RandomForestRegressor(), {"n_estimators": 0}),
        (RandomForestClassifier(), {"max_features": 1.5}),
        (GradientBoostingRegressor(), {"learning_rate": 2.0}),
        (MLPRegressor(), {"activation": "sigmoid"}),
        (MLPClassifier(), {"hidden_layer_sizes": ()}),
    ],
    ids=lambda v: _name(v) if not isinstance(v, dict) else next(iter(v)),
)
def test_invalid_hyperparameters_raise_value_error(model, parameters) -> None:
    y = Y_CLF if hasattr(model, "predict_proba") else Y_REG
    with pytest.raises(ValueError):
        clone(model).set_params(**parameters).fit(X, y)


@pytest.mark.parametrize(
    ("model", "parameters"),
    [
        (PCA(), {"n_components": 0}),
        (PCA(), {"n_components": 4}),
        (KMeans(), {"n_clusters": 0}),
        (KMeans(), {"init": "farthest"}),
        (DBSCAN(), {"eps": 0.0}),
        (DBSCAN(), {"min_samples": 0}),
    ],
    ids=lambda v: _name(v) if not isinstance(v, dict) else next(iter(v)),
)
def test_unsupervised_invalid_hyperparameters(model, parameters) -> None:
    with pytest.raises(ValueError):
        clone(model).set_params(**parameters).fit(X)


def test_classifiers_need_two_classes() -> None:
    for model in CLASSIFIERS:
        with pytest.raises(ValueError, match="at least 2 classes"):
            clone(model).fit(X, np.zeros(X.shape[0]))


@pytest.mark.parametrize(("model", "y"), RANDOMISED, ids=lambda v: _name(v))
def test_random_state_makes_results_reproducible(model, y) -> None:
    first = clone(model).set_params(random_state=7).fit(X, y).predict(X)
    second = clone(model).set_params(random_state=7).fit(X, y).predict(X)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_change_randomised_regressors() -> None:
    forest_a = RandomForestRegressor(n_estimators=5, random_state=1).fit(X, Y_REG)
    forest_b = RandomForestRegressor(n_estimators=5, random_state=2).fit(X, Y_REG)
    assert not np.allclose(forest_a.predict(X), forest_b.predict(X))


def test_kmeans_is_reproducible_for_a_seed() -> None:
    first = KMeans(3, random_state=5).fit(X).labels_
    second = KMeans(3, random_state=5).fit(X).labels_
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(("model", "y"), SUPERVISED, ids=lambda v: _name(v))
def test_estimators_compose_with_pipelines_and_clone(model, y) -> None:
    pipeline = make_pipeline(StandardScaler(), clone(model)).fit(X, y)
    assert pipeline.predict(X).shape == (X.shape[0],)
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert not hasattr(copy, "n_features_in_")


def test_registry_creates_every_student_algorithm() -> None:
    estimator = create_student_algorithm("random_forest_regressor", n_estimators=3)
    assert isinstance(estimator, RandomForestRegressor)
    assert estimator.n_estimators == 3
    with pytest.raises(ValueError, match="Unknown student algorithm"):
        create_student_algorithm("support_vector_machine")
