"""Analytic and differential tests for linear and logistic regression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as TrustedLinear
from sklearn.linear_model import LogisticRegression as TrustedLogistic
from sklearn.linear_model import Ridge

from dsm_project.algorithms.student import LinearRegression, LogisticRegression
from dsm_project.algorithms.student.linear_models import sigmoid, softmax


def test_exact_line_through_three_points() -> None:
    # y = 1 + 2x exactly, so the fit must recover the coefficients.
    X = np.array([[0.0], [1.0], [2.0]])
    model = LinearRegression().fit(X, [1.0, 3.0, 5.0])
    assert model.coef_ == pytest.approx([2.0])
    assert model.intercept_ == pytest.approx(1.0)
    assert model.predict([[10.0]]) == pytest.approx([21.0])


def test_hand_computed_least_squares_slope() -> None:
    # Points (0,0), (1,1), (2,1): slope = cov(x, y) / var(x) = 0.5,
    # intercept = mean(y) - 0.5 * mean(x) = 2/3 - 0.5 = 1/6.
    model = LinearRegression().fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 1.0])
    assert model.coef_[0] == pytest.approx(0.5)
    assert model.intercept_ == pytest.approx(1.0 / 6.0)


def test_gradient_descent_matches_normal_equation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 4.0 + rng.normal(scale=0.3, size=200)
    closed = LinearRegression().fit(X, y)
    iterative = LinearRegression(
        solver="gradient_descent", learning_rate=0.1, tol=1e-10
    ).fit(X, y)
    np.testing.assert_allclose(iterative.coef_, closed.coef_, atol=1e-6)
    assert iterative.intercept_ == pytest.approx(closed.intercept_, abs=1e-6)
    # Gradient descent on a convex quadratic never increases the loss.
    assert np.all(np.diff(iterative.loss_history_) <= 1e-12)


def test_matches_trusted_least_squares_and_ridge() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 5))
    y = X @ rng.normal(size=5) + rng.normal(size=150)
    ours = LinearRegression().fit(X, y)
    trusted = TrustedLinear().fit(X, y)
    np.testing.assert_allclose(ours.coef_, trusted.coef_, atol=1e-10)
    # sklearn's Ridge minimises ||y - Xw||^2 + a||w||^2, ours (1/2n)|| . ||^2
    # + (alpha/2)||w||^2, so a = n * alpha gives the same solution.
    alpha = 0.05
    ridge = LinearRegression(alpha=alpha).fit(X, y)
    trusted_ridge = Ridge(alpha=alpha * X.shape[0]).fit(X, y)
    np.testing.assert_allclose(ridge.coef_, trusted_ridge.coef_, atol=1e-10)
    assert ridge.intercept_ == pytest.approx(trusted_ridge.intercept_)


def test_ridge_shrinks_weights() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 3))
    y = X @ np.array([4.0, -3.0, 2.0])
    norms = [
        np.linalg.norm(LinearRegression(alpha=alpha).fit(X, y).coef_)
        for alpha in (0.0, 0.1, 1.0, 10.0)
    ]
    assert norms == sorted(norms, reverse=True)


def test_collinear_design_still_predicts() -> None:
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])  # second column = 2 * first
    model = LinearRegression().fit(X, [2.0, 4.0, 6.0])
    np.testing.assert_allclose(model.predict(X), [2.0, 4.0, 6.0], atol=1e-10)


def test_gradient_descent_divergence_is_reported() -> None:
    X = np.array([[100.0], [200.0], [300.0]])
    with pytest.raises(RuntimeError, match="diverged"):
        LinearRegression(solver="gradient_descent", learning_rate=1.0).fit(
            X, [1.0, 2.0, 3.0]
        )


def test_softmax_and_sigmoid_are_stable() -> None:
    probabilities = softmax(np.array([[1000.0, 1000.0], [-1000.0, 0.0]]))
    np.testing.assert_allclose(probabilities, [[0.5, 0.5], [0.0, 1.0]])
    np.testing.assert_allclose(sigmoid([0.0, 800.0, -800.0]), [0.5, 1.0, 0.0])


def test_logistic_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 4))
    one_hot = np.eye(3)[rng.integers(0, 3, size=30)]
    W = rng.normal(size=(4, 3))
    b = rng.normal(size=3)
    model = LogisticRegression()
    _, grad_w, grad_b = model._loss_and_gradient(X, one_hot, W, b, 0.1)
    step = 1e-6
    numeric = np.zeros_like(W)
    for i in range(W.shape[0]):
        for k in range(W.shape[1]):
            W[i, k] += step
            up = model._loss_and_gradient(X, one_hot, W, b, 0.1)[0]
            W[i, k] -= 2 * step
            down = model._loss_and_gradient(X, one_hot, W, b, 0.1)[0]
            W[i, k] += step
            numeric[i, k] = (up - down) / (2 * step)
    np.testing.assert_allclose(grad_w, numeric, atol=1e-7)
    assert grad_b.shape == (3,)


def test_two_class_softmax_reduces_to_sigmoid() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 2))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    model = LogisticRegression(alpha=0.01).fit(X, y)
    w = model.coef_[1] - model.coef_[0]
    b = model.intercept_[1] - model.intercept_[0]
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], sigmoid(X @ w + b))


def test_symmetric_data_gives_half_probability_at_the_boundary() -> None:
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = LogisticRegression(alpha=0.1).fit(X, [0, 0, 1, 1])
    assert model.predict_proba([[0.0]])[0, 1] == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_array_equal(model.predict(X), [0, 0, 1, 1])
    assert model.converged_


def test_matches_trusted_multinomial_logistic_regression() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 3))
    scores = X @ rng.normal(size=(3, 3))
    y = np.argmax(scores + rng.gumbel(size=scores.shape), axis=1)
    alpha = 0.01
    ours = LogisticRegression(alpha=alpha, learning_rate=1.0, tol=1e-9, max_iter=20_000)
    ours.fit(X, y)
    # sklearn minimises C * sum(loss) + 0.5 ||W||^2, i.e. C = 1 / (n * alpha).
    trusted = TrustedLogistic(C=1.0 / (X.shape[0] * alpha), tol=1e-12, max_iter=10_000)
    trusted.fit(X, y)
    np.testing.assert_allclose(
        ours.predict_proba(X), trusted.predict_proba(X), atol=1e-5
    )


def test_string_labels_are_preserved() -> None:
    X = np.array([[0.0], [0.2], [3.0], [3.2], [6.0], [6.2]])
    labels = np.array(["low", "low", "medium", "medium", "high", "high"])
    model = LogisticRegression(alpha=1e-3, max_iter=20_000).fit(X, labels)
    assert list(model.classes_) == ["high", "low", "medium"]
    np.testing.assert_array_equal(model.predict(X), labels)
