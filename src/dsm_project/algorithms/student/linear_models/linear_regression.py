r"""Ordinary least squares (optionally ridge) linear regression.

Model and objective
-------------------
For features :math:`x_i \in \mathbb{R}^d` and targets :math:`y_i`, the model is

.. math:: \hat y_i = w^\top x_i + b.

The fitted parameters minimise the (optionally L2-penalised) mean squared error

.. math::
    J(w, b) = \frac{1}{2n} \sum_{i=1}^n (y_i - w^\top x_i - b)^2
              + \frac{\alpha}{2} \lVert w \rVert_2^2 .

The intercept :math:`b` is never penalised.

Solvers
-------
``"normal_equation"``
    Centre :math:`X` and :math:`y`, then solve
    :math:`(X_c^\top X_c + n\alpha I) w = X_c^\top y_c` and recover
    :math:`b = \bar y - w^\top \bar x`. With ``alpha=0`` a least-squares
    solver is used so that rank-deficient designs still get the minimum-norm
    solution.
``"gradient_descent"``
    Repeat :math:`w \leftarrow w - \eta \nabla_w J`,
    :math:`b \leftarrow b - \eta \nabla_b J` with

    .. math::
        \nabla_w J = -\tfrac1n X^\top (y - Xw - b) + \alpha w, \qquad
        \nabla_b J = -\tfrac1n \textstyle\sum_i (y_i - w^\top x_i - b),

    stopping when the gradient norm falls below ``tol``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_choice,
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
    check_regression_targets,
)


class LinearRegression(RegressorMixin, BaseEstimator):
    """Least-squares linear regression with a closed-form or iterative solver.

    Parameters
    ----------
    solver : {"normal_equation", "gradient_descent"}, default="normal_equation"
        How the objective is minimised (see module docstring).
    alpha : float, default=0.0
        Non-negative L2 penalty on the weights. ``0`` gives ordinary least
        squares; a positive value gives ridge regression.
    learning_rate : float, default=0.05
        Step size for gradient descent. Features should be standardised,
        otherwise a single step size cannot suit every coordinate.
    max_iter : int, default=10_000
        Maximum number of gradient-descent updates.
    tol : float, default=1e-8
        Gradient-descent stops once the gradient norm is below this value.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted weights :math:`w`.
    intercept_ : float
        Fitted intercept :math:`b`.
    n_features_in_ : int
        Number of columns seen during ``fit``.
    loss_history_ : ndarray
        Objective value at each gradient-descent iteration (one value for the
        closed-form solver).
    n_iter_ : int
        Number of gradient-descent updates performed (0 for the closed form).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0]])
    >>> model = LinearRegression().fit(X, [1.0, 3.0, 5.0])
    >>> round(float(model.coef_[0]), 6), round(float(model.intercept_), 6)
    (2.0, 1.0)
    """

    def __init__(
        self,
        *,
        solver: str = "normal_equation",
        alpha: float = 0.0,
        learning_rate: float = 0.05,
        max_iter: int = 10_000,
        tol: float = 1e-8,
    ) -> None:
        self.solver = solver
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _objective(
        self, X: NDArray[np.float64], y: NDArray[np.float64], w: NDArray, b: float
    ) -> float:
        residual = y - X @ w - b
        return float(0.5 * np.mean(residual**2) + 0.5 * self.alpha * (w @ w))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Estimate the weights and intercept.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        LinearRegression
            The fitted estimator (``self``), so calls can be chained.

        Raises
        ------
        ValueError
            For invalid hyperparameters, mismatched shapes, or non-finite data.
        """

        solver = check_choice(
            self.solver, "solver", ("normal_equation", "gradient_descent")
        )
        alpha = check_float(self.alpha, "alpha", minimum=0.0)
        features = check_features(X)
        targets = check_regression_targets(y, features.shape[0])
        n_samples, n_features = features.shape

        if solver == "normal_equation":
            x_mean = features.mean(axis=0)
            y_mean = targets.mean()
            centred_x = features - x_mean
            centred_y = targets - y_mean
            if alpha == 0.0:
                weights = np.linalg.lstsq(centred_x, centred_y, rcond=None)[0]
            else:
                gram = centred_x.T @ centred_x + n_samples * alpha * np.eye(n_features)
                weights = np.linalg.solve(gram, centred_x.T @ centred_y)
            intercept = float(y_mean - x_mean @ weights)
            self.loss_history_ = np.array(
                [self._objective(features, targets, weights, intercept)]
            )
            self.n_iter_ = 0
        else:
            learning_rate = check_float(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
                inclusive_minimum=False,
            )
            max_iter = check_int(self.max_iter, "max_iter")
            tol = check_float(self.tol, "tol", minimum=0.0)
            weights = np.zeros(n_features)
            intercept = 0.0
            losses: list[float] = []
            iteration = 0
            for iteration in range(1, max_iter + 1):  # noqa: B007 - read after the loop
                with np.errstate(over="ignore", invalid="ignore"):
                    residual = targets - features @ weights - intercept
                    loss = 0.5 * np.mean(residual**2) + 0.5 * alpha * (
                        weights @ weights
                    )
                if not np.isfinite(loss):
                    raise RuntimeError(
                        "Gradient descent diverged; lower learning_rate or "
                        "standardise the features"
                    )
                losses.append(float(loss))
                grad_w = -(features.T @ residual) / n_samples + alpha * weights
                grad_b = -residual.mean()
                if np.sqrt(grad_w @ grad_w + grad_b**2) < tol:
                    break
                weights = weights - learning_rate * grad_w
                intercept = float(intercept - learning_rate * grad_b)
            self.loss_history_ = np.asarray(losses)
            self.n_iter_ = iteration

        self.coef_ = np.asarray(weights, dtype=float)
        self.intercept_ = float(intercept)
        self.n_features_in_ = n_features
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return :math:`Xw + b` for each row of ``X``.

        Raises
        ------
        NotFittedError
            If called before ``fit``.
        ValueError
            If ``X`` has the wrong number of columns or bad values.
        """

        check_is_fitted(self, "coef_")
        features = check_features(X)
        check_feature_count(self, features)
        return features @ self.coef_ + self.intercept_
