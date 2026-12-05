"""Gradient checks, learning behaviour, and reproducibility of the MLPs."""

from __future__ import annotations

import numpy as np
import pytest

from dsm_project.algorithms.student import MLPClassifier, MLPRegressor


def _numeric_gradient(model, X, target, weights, biases, layer: int) -> np.ndarray:
    step = 1e-6
    numeric = np.zeros_like(weights[layer])
    for index in np.ndindex(weights[layer].shape):
        weights[layer][index] += step
        up = model._loss_and_gradients(X, target, weights, biases)[0]
        weights[layer][index] -= 2 * step
        down = model._loss_and_gradients(X, target, weights, biases)[0]
        weights[layer][index] += step
        numeric[index] = (up - down) / (2 * step)
    return numeric


@pytest.mark.parametrize("activation", ["relu", "tanh"])
@pytest.mark.parametrize("model_class", [MLPRegressor, MLPClassifier])
def test_backpropagation_matches_finite_differences(model_class, activation) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 3))
    if model_class is MLPRegressor:
        target = rng.normal(size=(15, 1))
    else:
        target = np.eye(3)[rng.integers(0, 3, size=15)]
    model = model_class(hidden_layer_sizes=(4, 3), activation=activation, alpha=0.3)
    model._validate_hyperparameters()
    weights, biases = model._initialise([3, 4, 3, target.shape[1]], rng)
    _, grad_w, _ = model._loss_and_gradients(X, target, weights, biases)
    for layer in range(3):
        numeric = _numeric_gradient(model, X, target, weights, biases, layer)
        np.testing.assert_allclose(grad_w[layer], numeric, rtol=1e-4, atol=1e-7)


def test_regressor_learns_a_nonlinear_function() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(600, 1))
    y = np.sin(2 * X[:, 0]) * 10 + 50
    model = MLPRegressor(hidden_layer_sizes=(32, 16), max_epochs=400, random_state=0)
    model.fit(X, y)
    error = np.mean(np.abs(model.predict(X) - y))
    assert error < 1.0  # targets vary over +/- 10 units around 50
    assert model.loss_curve_[-1] < model.loss_curve_[0]


def test_classifier_solves_xor() -> None:
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25, dtype=float)
    y = np.array([0, 1, 1, 0] * 25)
    model = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.05,
        max_epochs=300,
        early_stopping=False,
        random_state=0,
    ).fit(X, y)
    np.testing.assert_array_equal(model.predict(X[:4]), [0, 1, 1, 0])


def test_early_stopping_restores_the_best_epoch() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 4))
    y = X[:, 0] + rng.normal(scale=2.0, size=200)  # noisy: overfitting is likely
    model = MLPRegressor(
        hidden_layer_sizes=(64,), max_epochs=200, n_iter_no_change=5, random_state=0
    ).fit(X, y)
    curve = model.validation_loss_curve_
    assert model.best_epoch_ == int(np.argmin(curve)) + 1
    assert model.n_iter_ <= model.best_epoch_ + 5


def test_sgd_solver_trains() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 2))
    y = 2 * X[:, 0] - X[:, 1]
    model = MLPRegressor(
        hidden_layer_sizes=(16,),
        solver="sgd",
        learning_rate=0.05,
        max_epochs=100,
        random_state=0,
    ).fit(X, y)
    assert np.mean((model.predict(X) - y) ** 2) < 0.1 * np.var(y)


def test_target_standardisation_is_undone_at_prediction() -> None:
    X = np.linspace(0, 1, 200)[:, None]
    y = 1000 + 20 * X[:, 0]  # large offset, small spread
    model = MLPRegressor(hidden_layer_sizes=(8,), max_epochs=200, random_state=0)
    model.fit(X, y)
    assert model.y_mean_ == pytest.approx(y.mean())
    assert model.y_scale_ == pytest.approx(y.std())
    # Predictions come back in the original units, not standard units.
    predictions = model.predict(X)
    assert abs(predictions.mean() - y.mean()) < 1.0
    assert np.corrcoef(predictions, y)[0, 1] > 0.99


def test_divergence_is_reported() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 2)) * 1e3
    y = rng.normal(size=100)
    with pytest.raises(RuntimeError, match="diverged"):
        MLPRegressor(
            hidden_layer_sizes=(8,),
            solver="sgd",
            learning_rate=10.0,
            early_stopping=False,
            max_epochs=50,
            random_state=0,
        ).fit(X, y)
