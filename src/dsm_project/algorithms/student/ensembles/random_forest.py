r"""Random forests: averages of decorrelated, bootstrapped CART trees.

Algorithm (Breiman, 2001)
-------------------------
For :math:`b = 1, \dots, B`:

1. draw a bootstrap sample: :math:`n` row indices sampled *with replacement*;
2. grow a CART tree on it, but at every node only consider a random subset of
   ``max_features`` features.

Predict with the average of the trees (regression) or the average of their
class shares (classification):

.. math:: \hat f(x) = \frac1B \sum_{b=1}^B T_b(x).

Why it works: averaging :math:`B` trees with variance :math:`\sigma^2` and
pairwise correlation :math:`\rho` gives variance
:math:`\rho\sigma^2 + (1-\rho)\sigma^2 / B`. Bootstrapping and feature
subsampling lower :math:`\rho`, so the forest is much less variable than one
deep tree while keeping its low bias.

Out-of-bag (OOB) evaluation: each tree never sees roughly
:math:`(1 - 1/n)^n \approx 37\%` of the rows, so predicting every row with only
the trees that did not train on it gives a free validation estimate.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_class_labels,
    check_feature_count,
    check_features,
    check_int,
    check_is_fitted,
    check_random_state,
    check_regression_targets,
)
from dsm_project.algorithms.student.trees.cart import (
    BinMapper,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


class _BaseForest(BaseEstimator):
    """Bootstrap loop, OOB bookkeeping, and importance averaging."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.max_bins = max_bins
        self.random_state = random_state

    def _make_tree(self, seed: int) -> DecisionTreeRegressor | DecisionTreeClassifier:
        raise NotImplementedError

    def _grow(self, X: NDArray[np.float64], y: NDArray, n_classes: int) -> None:
        n_estimators = check_int(self.n_estimators, "n_estimators")
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score requires bootstrap=True")
        rng = check_random_state(self.random_state)
        mapper = BinMapper(check_int(self.max_bins, "max_bins", minimum=2)).fit(X)
        binned = mapper.transform(X)
        n_samples = X.shape[0]
        self.estimators_ = []
        self.bootstrap_rows_ = []
        for _ in range(n_estimators):
            seed = int(rng.integers(0, 2**31 - 1))
            rows = (
                rng.integers(0, n_samples, size=n_samples)
                if self.bootstrap
                else np.arange(n_samples)
            )
            tree = self._make_tree(seed)
            tree._fit_tree(
                X, y, n_classes, binned=binned, n_bins=mapper.n_bins_, rows=rows
            )
            self.estimators_.append(tree)
            self.bootstrap_rows_.append(rows)
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        self.n_features_in_ = X.shape[1]

    def _oob_sums(self, X: NDArray[np.float64], width: int) -> tuple[NDArray, NDArray]:
        """Sum of out-of-bag predictions per row and how many trees contributed."""

        totals = np.zeros((X.shape[0], width))
        counts = np.zeros(X.shape[0])
        for tree, rows in zip(self.estimators_, self.bootstrap_rows_, strict=True):
            unseen = np.ones(X.shape[0], dtype=bool)
            unseen[rows] = False
            if not unseen.any():
                continue
            leaves = tree.tree_.apply(X[unseen])
            totals[unseen] += tree.tree_.value[leaves]
            counts[unseen] += 1
        return totals, counts

    def _check_X(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_")
        features = check_features(X)
        check_feature_count(self, features)
        return features


class RandomForestRegressor(RegressorMixin, _BaseForest):
    """Average of bootstrapped regression trees.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    max_depth, min_samples_split, min_samples_leaf : optional
        Passed to every tree (see :class:`DecisionTreeRegressor`).
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
        Features examined at each split. ``1.0`` (all features) is plain
        bagging; smaller values decorrelate the trees further.
    bootstrap : bool, default=True
        Train each tree on a bootstrap sample instead of all rows.
    oob_score : bool, default=False
        Compute the out-of-bag :math:`R^2` after fitting.
    max_bins : int, default=256
        Candidate thresholds per feature.
    random_state : int or None, default=None
        Seed controlling bootstraps and feature subsets.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees.
    feature_importances_ : ndarray of shape (n_features,)
        Mean impurity-based importance over the trees.
    oob_prediction_ : ndarray of shape (n_samples,)
        Out-of-bag prediction of each training row (NaN if never left out).
    oob_score_ : float
        Out-of-bag :math:`R^2`.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            oob_score=oob_score,
            max_bins=max_bins,
            random_state=random_state,
        )

    def _make_tree(self, seed: int) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_bins=self.max_bins,
            random_state=seed,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow ``n_estimators`` bootstrapped regression trees."""

        features = check_features(X)
        targets = check_regression_targets(y, features.shape[0])
        self._grow(features, targets, n_classes=0)
        if self.oob_score:
            totals, counts = self._oob_sums(features, 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                prediction = totals[:, 0] / counts
            self.oob_prediction_ = prediction
            seen = counts > 0
            residual = targets[seen] - prediction[seen]
            total = np.sum((targets[seen] - targets[seen].mean()) ** 2)
            self.oob_score_ = float(1.0 - np.sum(residual**2) / total)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' predictions."""

        features = self._check_X(X)
        return np.mean(
            [
                tree.tree_.value[tree.tree_.apply(features), 0]
                for tree in self.estimators_
            ],
            axis=0,
        )


class RandomForestClassifier(ClassifierMixin, _BaseForest):
    """Average of bootstrapped classification trees.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Features examined at each split.
    criterion : {"gini", "entropy"}, default="gini"
        Split impurity used by every tree.
    Other parameters
        As in :class:`RandomForestRegressor`.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    estimators_ : list of DecisionTreeClassifier
        The fitted trees.
    oob_score_ : float
        Out-of-bag accuracy (if ``oob_score=True``).
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            oob_score=oob_score,
            max_bins=max_bins,
            random_state=random_state,
        )
        self.criterion = criterion

    def _make_tree(self, seed: int) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_bins=self.max_bins,
            random_state=seed,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow ``n_estimators`` bootstrapped classification trees."""

        features = check_features(X)
        self.classes_, encoded = check_class_labels(y, features.shape[0])
        self._grow(features, encoded, n_classes=self.classes_.shape[0])
        if self.oob_score:
            totals, counts = self._oob_sums(features, self.classes_.shape[0])
            seen = counts > 0
            predicted = np.argmax(totals[seen], axis=1)
            self.oob_score_ = float(np.mean(predicted == encoded[seen]))
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' class shares."""

        features = self._check_X(X)
        return np.mean(
            [tree.tree_.value[tree.tree_.apply(features)] for tree in self.estimators_],
            axis=0,
        )

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class with the highest averaged share."""

        probabilities = self.predict_proba(X)  # checks fitting first
        return self.classes_[np.argmax(probabilities, axis=1)]
