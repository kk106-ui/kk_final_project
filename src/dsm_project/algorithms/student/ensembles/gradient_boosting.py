r"""Gradient boosting with regression trees (squared-error loss).

Algorithm (Friedman, 2001)
--------------------------
Boosting builds an *additive* model one small tree at a time, each tree fixing
what the current model still gets wrong:

1. start from a constant, :math:`F_0(x) = \bar y` (the minimiser of the loss);
2. for :math:`m = 1, \dots, M`:

   a. compute the negative gradient of the loss
      :math:`L = \tfrac12 (y - F)^2` at every training row; for squared error
      this is simply the residual :math:`r_i = y_i - F_{m-1}(x_i)`;
   b. fit a shallow regression tree :math:`h_m` to the residuals (optionally on
      a random ``subsample`` of rows, which is *stochastic* gradient boosting);
   c. update :math:`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)` with learning rate
      :math:`0 < \nu \le 1`.

A small :math:`\nu` with many trees generalises better than a large step
with few trees (shrinkage). Optionally, a share of the training rows is held
back and boosting stops once their loss has not improved for
``n_iter_no_change`` rounds.

Unlike a random forest, whose trees are independent and averaged to reduce
variance, boosting's trees are fitted *sequentially* to reduce bias.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
    check_random_state,
    check_regression_targets,
)
from dsm_project.algorithms.student.trees.cart import BinMapper, DecisionTreeRegressor


class GradientBoostingRegressor(RegressorMixin, BaseEstimator):
    """Least-squares gradient boosting with CART base learners.

    Parameters
    ----------
    n_estimators : int, default=200
        Maximum number of boosting rounds :math:`M`.
    learning_rate : float, default=0.1
        Shrinkage :math:`\\nu` applied to every tree, in (0, 1].
    max_depth : int, default=3
        Depth of each tree; depth :math:`d` allows interactions between up to
        :math:`d` features.
    min_samples_leaf : int, default=1
        Minimum rows per leaf in each tree.
    subsample : float, default=1.0
        Share of rows drawn (without replacement) for each tree.
    validation_fraction : float, default=0.1
        Share of training rows held back for early stopping (only used when
        ``n_iter_no_change`` is set).
    n_iter_no_change : int or None, default=None
        Stop when the held-back loss has not improved for this many rounds.
    max_bins : int, default=256
        Candidate thresholds per feature.
    random_state : int or None, default=None
        Seed for subsampling and the early-stopping split.

    Attributes
    ----------
    init_ : float
        Initial constant prediction :math:`F_0`.
    estimators_ : list of DecisionTreeRegressor
        Fitted trees :math:`h_1, \\dots, h_M`.
    n_estimators_ : int
        Number of rounds actually kept (smaller than ``n_estimators`` after
        early stopping).
    train_score_ : ndarray of shape (n_estimators_,)
        Training mean squared error after each round.
    validation_score_ : ndarray
        Held-back mean squared error after each round (empty without early
        stopping).
    feature_importances_ : ndarray of shape (n_features,)
        Mean importance over the trees.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.max_bins = max_bins
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Run the boosting rounds on the training data."""

        n_estimators = check_int(self.n_estimators, "n_estimators")
        learning_rate = check_float(
            self.learning_rate,
            "learning_rate",
            minimum=0.0,
            maximum=1.0,
            inclusive_minimum=False,
        )
        check_int(self.max_depth, "max_depth")
        subsample = check_float(
            self.subsample,
            "subsample",
            minimum=0.0,
            maximum=1.0,
            inclusive_minimum=False,
        )
        patience = (
            None
            if self.n_iter_no_change is None
            else check_int(self.n_iter_no_change, "n_iter_no_change")
        )
        features = check_features(X)
        targets = check_regression_targets(y, features.shape[0])
        rng = check_random_state(self.random_state)

        n_samples = features.shape[0]
        train_rows = np.arange(n_samples)
        held_rows = np.empty(0, dtype=np.int64)
        if patience is not None:
            fraction = check_float(
                self.validation_fraction,
                "validation_fraction",
                minimum=0.0,
                maximum=1.0,
                inclusive_minimum=False,
                inclusive_maximum=False,
            )
            order = rng.permutation(n_samples)
            n_held = max(1, int(round(fraction * n_samples)))
            held_rows, train_rows = np.sort(order[:n_held]), np.sort(order[n_held:])

        mapper = BinMapper(check_int(self.max_bins, "max_bins", minimum=2)).fit(
            features
        )
        binned = mapper.transform(features)
        self.init_ = float(targets[train_rows].mean())
        current = np.full(n_samples, self.init_)
        n_draw = max(1, int(round(subsample * train_rows.shape[0])))

        estimators: list[DecisionTreeRegressor] = []
        train_score: list[float] = []
        held_score: list[float] = []
        best_loss, best_round, rounds_without_gain = np.inf, 0, 0
        for _ in range(n_estimators):
            residual = targets - current  # negative gradient of squared error
            rows = (
                train_rows
                if subsample >= 1.0
                else np.sort(rng.choice(train_rows, size=n_draw, replace=False))
            )
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_bins=self.max_bins,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree._fit_tree(
                features, residual, 0, binned=binned, n_bins=mapper.n_bins_, rows=rows
            )
            current = (
                current
                + learning_rate * tree.tree_.value[tree.tree_.apply(features), 0]
            )
            estimators.append(tree)
            train_score.append(
                float(np.mean((targets[train_rows] - current[train_rows]) ** 2))
            )
            if patience is not None:
                loss = float(np.mean((targets[held_rows] - current[held_rows]) ** 2))
                held_score.append(loss)
                if loss < best_loss - 1e-12:
                    best_loss, best_round, rounds_without_gain = (
                        loss,
                        len(estimators),
                        0,
                    )
                else:
                    rounds_without_gain += 1
                    if rounds_without_gain >= patience:
                        break

        if patience is not None:
            # Keep only the rounds up to the best held-back loss.
            estimators = estimators[:best_round]
            train_score = train_score[:best_round]
        self.estimators_ = estimators
        self.n_estimators_ = len(estimators)
        self.train_score_ = np.asarray(train_score)
        self.validation_score_ = np.asarray(held_score)
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in estimators], axis=0
        )
        self.n_features_in_ = features.shape[1]
        return self

    def staged_predict(self, X: ArrayLike):
        """Yield the prediction after each boosting round (for learning curves)."""

        check_is_fitted(self, "estimators_")
        features = check_features(X)
        check_feature_count(self, features)
        prediction = np.full(features.shape[0], self.init_)
        for tree in self.estimators_:
            prediction = (
                prediction
                + self.learning_rate * tree.tree_.value[tree.tree_.apply(features), 0]
            )
            yield prediction.copy()

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        r"""Return :math:`F_0 + \nu \sum_m h_m(x)` for each row."""

        check_is_fitted(self, "estimators_")
        features = check_features(X)
        check_feature_count(self, features)
        prediction = np.full(features.shape[0], self.init_)
        for tree in self.estimators_:
            prediction += (
                self.learning_rate * tree.tree_.value[tree.tree_.apply(features), 0]
            )
        return prediction
