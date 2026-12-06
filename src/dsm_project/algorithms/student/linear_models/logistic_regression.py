r"""Multinomial (softmax) logistic regression trained by gradient descent.

Model
-----
With :math:`K` classes the model keeps one weight vector per class,
:math:`W \in \mathbb{R}^{d \times K}` and :math:`b \in \mathbb{R}^K`, and turns
the scores :math:`z_i = W^\top x_i + b` into probabilities with the softmax

.. math:: p_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^K e^{z_{ij}}} .

With :math:`K = 2` this is exactly binary logistic regression: the probability
of class 1 is :math:`\sigma\big((w_1 - w_0)^\top x + b_1 - b_0\big)` where
:math:`\sigma(t) = 1 / (1 + e^{-t})` is the sigmoid.

Objective and update
--------------------
The fitted parameters minimise the average cross-entropy plus an L2 penalty

.. math::
    J(W, b) = -\frac1n \sum_{i=1}^n \log p_{i, y_i}
              + \frac{\alpha}{2} \lVert W \rVert_F^2 ,

whose gradients have the compact form (:math:`Y` is the one-hot label matrix)

.. math::
    \nabla_W J = \tfrac1n X^\top (P - Y) + \alpha W, \qquad
    \nabla_b J = \tfrac1n (P - Y)^\top \mathbf 1 .

Gradient descent repeats :math:`W \leftarrow W - \eta \nabla_W J` until the
gradient norm is below ``tol``. The objective is convex, so with a small enough
step this converges to the global minimum.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student._validation import (
    check_class_labels,
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
)


def softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise softmax, shifted by the row maximum to avoid overflow."""

    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def sigmoid(values: ArrayLike) -> NDArray[np.float64]:
    """Numerically stable logistic function :math:`1 / (1 + e^{-t})`."""

    t = np.asarray(values, dtype=float)
    out = np.empty_like(t)
    positive = t >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-t[positive]))
    exp_t = np.exp(t[~positive])
    out[~positive] = exp_t / (1.0 + exp_t)
    return out


class LogisticRegression(ClassifierMixin, BaseEstimator):
    """Softmax logistic regression for two or more classes.

    Parameters
    ----------
    alpha : float, default=1e-4
        Non-negative L2 penalty on the weights (not the intercepts).
    learning_rate : float, default=0.5
        Gradient-descent step size. Use standardised features.
    max_iter : int, default=5_000
        Maximum number of gradient-descent updates.
    tol : float, default=1e-6
        Stop when the norm of the full gradient falls below this value.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels; column ``k`` of ``predict_proba`` refers to
        ``classes_[k]``.
    coef_ : ndarray of shape (n_classes, n_features)
        One weight vector per class (rows of :math:`W^\\top`).
    intercept_ : ndarray of shape (n_classes,)
        One intercept per class.
    loss_history_ : ndarray of shape (n_iter_,)
        Penalised cross-entropy at each iteration.
    n_iter_ : int
        Number of updates performed.
    converged_ : bool
        Whether the gradient-norm criterion was met before ``max_iter``.
    """

    def __init__(
        self,
        *,
        alpha: float = 1e-4,
        learning_rate: float = 0.5,
        max_iter: int = 5_000,
        tol: float = 1e-6,
    ) -> None:
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _loss_and_gradient(
        self,
        X: NDArray[np.float64],
        one_hot: NDArray[np.float64],
        weights: NDArray[np.float64],
        bias: NDArray[np.float64],
        alpha: float,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Return the penalised cross-entropy and its gradients."""

        n_samples = X.shape[0]
        probabilities = softmax(X @ weights + bias)
        chosen = np.clip((probabilities * one_hot).sum(axis=1), 1e-300, None)
        loss = float(-np.mean(np.log(chosen)) + 0.5 * alpha * np.sum(weights**2))
        error = (probabilities - one_hot) / n_samples
        grad_w = X.T @ error + alpha * weights
        grad_b = error.sum(axis=0)
        return loss, grad_w, grad_b

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the class weights by gradient descent.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features (standardise them first).
        y : array-like of shape (n_samples,)
            Class labels; at least two distinct values.

        Returns
        -------
        LogisticRegression
            The fitted estimator.
        """

        alpha = check_float(self.alpha, "alpha", minimum=0.0)
        learning_rate = check_float(
            self.learning_rate, "learning_rate", minimum=0.0, inclusive_minimum=False
        )
        max_iter = check_int(self.max_iter, "max_iter")
        tol = check_float(self.tol, "tol", minimum=0.0)
        features = check_features(X)
        classes, encoded = check_class_labels(y, features.shape[0])
        n_classes = classes.shape[0]
        one_hot = np.eye(n_classes)[encoded]

        weights = np.zeros((features.shape[1], n_classes))
        bias = np.zeros(n_classes)
        losses: list[float] = []
        converged = False
        iteration = 0
        for iteration in range(1, max_iter + 1):  # noqa: B007 - read after the loop
            loss, grad_w, grad_b = self._loss_and_gradient(
                features, one_hot, weights, bias, alpha
            )
            losses.append(loss)
            if np.sqrt(np.sum(grad_w**2) + np.sum(grad_b**2)) < tol:
                converged = True
                break
            weights -= learning_rate * grad_w
            bias -= learning_rate * grad_b

        self.classes_ = classes
        self.coef_ = weights.T.copy()
        self.intercept_ = bias.copy()
        self.loss_history_ = np.asarray(losses)
        self.n_iter_ = iteration
        self.converged_ = converged
        self.n_features_in_ = features.shape[1]
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the class scores :math:`z = W^\\top x + b` for each row."""

        check_is_fitted(self, "coef_")
        features = check_features(X)
        check_feature_count(self, features)
        return features @ self.coef_.T + self.intercept_

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities; each row sums to one."""

        return softmax(self.decision_function(X))

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class label for each row."""

        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]
