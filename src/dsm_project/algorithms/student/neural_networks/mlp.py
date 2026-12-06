r"""Fully connected feed-forward neural networks (multilayer perceptrons).

Forward pass
------------
With input :math:`a^{(0)} = x` and layers :math:`\ell = 1, \dots, L`,

.. math::
    z^{(\ell)} = a^{(\ell-1)} W^{(\ell)} + b^{(\ell)}, \qquad
    a^{(\ell)} = \phi\big(z^{(\ell)}\big) \quad (\ell < L),

where :math:`\phi` is ReLU, :math:`\max(0, z)`, or :math:`\tanh z`. The last
layer is linear for regression and softmax for classification.

Loss
----
* Regression: :math:`J = \frac{1}{2n}\sum_i (\hat y_i - y_i)^2 +
  \frac{\alpha}{2n}\sum_\ell \lVert W^{(\ell)} \rVert_F^2`. Targets are
  standardised internally, so :math:`\hat y` and :math:`y` are in standard
  units during training.
* Classification: average cross-entropy :math:`-\frac1n\sum_i \log p_{i,y_i}`
  plus the same penalty.

Backpropagation
---------------
With :math:`\delta^{(L)} = (\hat Y - Y)/n` (true for both losses above),

.. math::
    \nabla_{W^{(\ell)}} J = a^{(\ell-1)\top}\delta^{(\ell)}
        + \tfrac{\alpha}{n} W^{(\ell)},
    \qquad \nabla_{b^{(\ell)}} J = \mathbf 1^\top \delta^{(\ell)},

    \delta^{(\ell-1)} = \big(\delta^{(\ell)} W^{(\ell)\top}\big) \odot
    \phi'\big(z^{(\ell-1)}\big).

Optimisation
------------
Mini-batch Adam (Kingma and Ba, 2015) or plain stochastic gradient descent.
Rows are reshuffled every epoch with a seeded generator. With
``early_stopping=True`` a share of the training rows is held back, and the
weights from the epoch with the lowest held-back loss are restored at the end.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_choice,
    check_class_labels,
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
    check_random_state,
    check_regression_targets,
)
from dsm_project.algorithms.student.linear_models.logistic_regression import softmax

Params = list[NDArray[np.float64]]


class _BaseMLP(BaseEstimator):
    """Network construction, forward/backward passes, and the training loop."""

    _task = ""

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        max_epochs: int = 200,
        early_stopping: bool = True,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 15,
        tol: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    # ----- building blocks -------------------------------------------------
    def _activate(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(z, 0.0) if self.activation == "relu" else np.tanh(z)

    def _activation_derivative(
        self, z: NDArray[np.float64], a: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return (z > 0).astype(float) if self.activation == "relu" else 1.0 - a**2

    def _output(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return z if self._task == "regression" else softmax(z)

    def _initialise(
        self, sizes: list[int], rng: np.random.Generator
    ) -> tuple[Params, Params]:
        """He initialisation for ReLU, Glorot (Xavier) for tanh."""

        weights, biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            scale = (
                np.sqrt(2.0 / fan_in)
                if self.activation == "relu"
                else np.sqrt(2.0 / (fan_in + fan_out))
            )
            weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            biases.append(np.zeros(fan_out))
        return weights, biases

    def _forward(
        self, X: NDArray[np.float64], weights: Params, biases: Params
    ) -> tuple[list[NDArray], list[NDArray]]:
        """Return pre-activations ``zs`` and activations ``activations``."""

        activations = [X]
        zs = []
        for layer, (W, b) in enumerate(zip(weights, biases, strict=True)):
            z = activations[-1] @ W + b
            zs.append(z)
            last = layer == len(weights) - 1
            activations.append(self._output(z) if last else self._activate(z))
        return zs, activations

    def _loss(self, output: NDArray, target: NDArray, weights: Params, n: int) -> float:
        penalty = 0.5 * self.alpha / n * sum(np.sum(W**2) for W in weights)
        if self._task == "regression":
            return float(
                0.5 * np.mean(np.sum((output - target) ** 2, axis=1)) + penalty
            )
        chosen = np.clip(np.sum(output * target, axis=1), 1e-300, None)
        return float(-np.mean(np.log(chosen)) + penalty)

    def _loss_and_gradients(
        self,
        X: NDArray[np.float64],
        target: NDArray[np.float64],
        weights: Params,
        biases: Params,
    ) -> tuple[float, Params, Params]:
        """Loss on a batch and its exact gradients via backpropagation."""

        n = X.shape[0]
        zs, activations = self._forward(X, weights, biases)
        loss = self._loss(activations[-1], target, weights, n)
        delta = (activations[-1] - target) / n
        grad_w: Params = [np.empty(0)] * len(weights)
        grad_b: Params = [np.empty(0)] * len(weights)
        for layer in range(len(weights) - 1, -1, -1):
            grad_w[layer] = (
                activations[layer].T @ delta + self.alpha / n * weights[layer]
            )
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ weights[layer].T) * self._activation_derivative(
                    zs[layer - 1], activations[layer]
                )
        return loss, grad_w, grad_b

    # ----- training ---------------------------------------------------------
    def _validate_hyperparameters(self) -> None:
        sizes = self.hidden_layer_sizes
        if isinstance(sizes, int | np.integer):
            sizes = (int(sizes),)
        if len(sizes) == 0:
            raise ValueError("hidden_layer_sizes must contain at least one layer")
        for size in sizes:
            check_int(size, "hidden layer size")
        self._hidden = tuple(int(size) for size in sizes)
        check_choice(self.activation, "activation", ("relu", "tanh"))
        check_choice(self.solver, "solver", ("adam", "sgd"))
        check_float(self.alpha, "alpha", minimum=0.0)
        check_float(
            self.learning_rate, "learning_rate", minimum=0.0, inclusive_minimum=False
        )
        check_int(self.batch_size, "batch_size")
        check_int(self.max_epochs, "max_epochs")
        check_int(self.n_iter_no_change, "n_iter_no_change")
        check_float(self.tol, "tol", minimum=0.0)
        if self.early_stopping:
            check_float(
                self.validation_fraction,
                "validation_fraction",
                minimum=0.0,
                maximum=1.0,
                inclusive_minimum=False,
                inclusive_maximum=False,
            )

    def _train(self, X: NDArray[np.float64], target: NDArray[np.float64]) -> None:
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]
        train_rows = np.arange(n_samples)
        held_rows = np.empty(0, dtype=np.int64)
        if self.early_stopping:
            order = rng.permutation(n_samples)
            n_held = max(1, int(round(self.validation_fraction * n_samples)))
            if n_held >= n_samples:
                raise ValueError("validation_fraction leaves no training rows")
            held_rows, train_rows = order[:n_held], order[n_held:]

        sizes = [X.shape[1], *self._hidden, target.shape[1]]
        weights, biases = self._initialise(sizes, rng)
        params = weights + biases
        first_moment = [np.zeros_like(p) for p in params]
        second_moment = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        losses: list[float] = []
        held_losses: list[float] = []
        best = (np.inf, [p.copy() for p in params], 0)
        stale = 0
        epoch = 0
        for epoch in range(1, self.max_epochs + 1):
            shuffled = rng.permutation(train_rows)
            epoch_loss = 0.0
            for start in range(0, shuffled.shape[0], self.batch_size):
                batch = shuffled[start : start + self.batch_size]
                loss, grad_w, grad_b = self._loss_and_gradients(
                    X[batch], target[batch], weights, biases
                )
                epoch_loss += loss * batch.shape[0]
                grads = grad_w + grad_b
                step += 1
                for index, (param, grad) in enumerate(zip(params, grads, strict=True)):
                    if self.solver == "sgd":
                        param -= self.learning_rate * grad
                        continue
                    first_moment[index] = (
                        beta1 * first_moment[index] + (1 - beta1) * grad
                    )
                    second_moment[index] = (
                        beta2 * second_moment[index] + (1 - beta2) * grad**2
                    )
                    m_hat = first_moment[index] / (1 - beta1**step)
                    v_hat = second_moment[index] / (1 - beta2**step)
                    param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            losses.append(epoch_loss / shuffled.shape[0])
            if not np.isfinite(losses[-1]):
                raise RuntimeError("Training diverged; lower learning_rate")

            monitored = losses[-1]
            if self.early_stopping:
                _, activations = self._forward(X[held_rows], weights, biases)
                monitored = self._loss(
                    activations[-1], target[held_rows], weights, held_rows.shape[0]
                )
                held_losses.append(monitored)
            if monitored < best[0] - self.tol:
                best = (monitored, [p.copy() for p in params], epoch)
                stale = 0
            else:
                stale += 1
                if stale >= self.n_iter_no_change:
                    break

        n_layers = len(weights)
        restored = best[1] if self.early_stopping else params
        self.coefs_ = [p.copy() for p in restored[:n_layers]]
        self.intercepts_ = [p.copy() for p in restored[n_layers:]]
        self.loss_curve_ = np.asarray(losses)
        self.validation_loss_curve_ = np.asarray(held_losses)
        self.best_epoch_ = int(best[2]) if self.early_stopping else epoch
        self.n_iter_ = epoch
        self.n_features_in_ = X.shape[1]

    def _raw_output(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "coefs_")
        features = check_features(X)
        check_feature_count(self, features)
        _, activations = self._forward(features, self.coefs_, self.intercepts_)
        return activations[-1]


class MLPRegressor(RegressorMixin, _BaseMLP):
    """Neural network for regression with a linear output unit.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(64, 32)
        Width of each hidden layer.
    activation : {"relu", "tanh"}, default="relu"
        Hidden-layer non-linearity.
    solver : {"adam", "sgd"}, default="adam"
        Mini-batch optimiser.
    alpha : float, default=1e-4
        L2 penalty on the weights.
    learning_rate : float, default=1e-3
        Step size of the optimiser.
    batch_size : int, default=128
        Rows per gradient step.
    max_epochs : int, default=200
        Maximum passes over the training rows.
    early_stopping : bool, default=True
        Hold back ``validation_fraction`` of the rows and keep the best epoch.
    validation_fraction : float, default=0.1
        Share of rows held back when early stopping.
    n_iter_no_change : int, default=15
        Epochs without improvement before stopping.
    tol : float, default=1e-6
        Minimum improvement that counts.
    random_state : int or None, default=None
        Seed for initial weights, shuffling, and the held-back split.

    Attributes
    ----------
    coefs_, intercepts_ : list of ndarray
        Weights and biases of each layer.
    loss_curve_ : ndarray
        Training loss (standardised units) per epoch.
    validation_loss_curve_ : ndarray
        Held-back loss per epoch (empty without early stopping).
    best_epoch_ : int
        Epoch whose weights were kept.
    y_mean_, y_scale_ : float
        Target standardisation used during training.
    """

    _task = "regression"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network on standardised targets."""

        self._validate_hyperparameters()
        features = check_features(X, min_samples=2)
        targets = check_regression_targets(y, features.shape[0])
        self.y_mean_ = float(targets.mean())
        self.y_scale_ = float(targets.std()) or 1.0
        standardised = ((targets - self.y_mean_) / self.y_scale_)[:, None]
        self._train(features, standardised)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return predictions in the original target units."""

        return self._raw_output(X)[:, 0] * self.y_scale_ + self.y_mean_


class MLPClassifier(ClassifierMixin, _BaseMLP):
    """Neural network for classification with a softmax output layer.

    Parameters
    ----------
    hidden_layer_sizes, activation, solver, alpha, learning_rate, batch_size,
    max_epochs, early_stopping, validation_fraction, n_iter_no_change, tol,
    random_state
        As in :class:`MLPRegressor`.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    coefs_, intercepts_, loss_curve_, validation_loss_curve_, best_epoch_
        As in :class:`MLPRegressor` (losses are cross-entropy).
    """

    _task = "classification"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network on one-hot encoded labels."""

        self._validate_hyperparameters()
        features = check_features(X, min_samples=2)
        self.classes_, encoded = check_class_labels(y, features.shape[0])
        one_hot = np.eye(self.classes_.shape[0])[encoded]
        self._train(features, one_hot)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return softmax class probabilities."""

        return self._raw_output(X)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class."""

        probabilities = self.predict_proba(X)  # checks fitting first
        return self.classes_[np.argmax(probabilities, axis=1)]
