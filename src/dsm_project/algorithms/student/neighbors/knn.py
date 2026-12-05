r"""k-nearest-neighbour classification and regression.

Idea
----
KNN stores the training set and, for a new point :math:`x`, finds the
:math:`k` training points closest to it,

.. math::
    \mathcal N_k(x) = \text{the } k \text{ indices } i \text{ with the smallest }
    d(x, x_i),

where :math:`d` is the Euclidean distance
:math:`\lVert x - x_i \rVert_2` or the Manhattan distance
:math:`\lVert x - x_i \rVert_1`.

* **Regression** predicts a (weighted) mean of the neighbours' targets,
  :math:`\hat y(x) = \sum_{i \in \mathcal N_k} \omega_i y_i / \sum \omega_i`.
* **Classification** predicts the class with the largest (weighted) vote,
  and ``predict_proba`` returns the vote shares.

With ``weights="uniform"`` every neighbour has :math:`\omega_i = 1`; with
``weights="distance"`` it has :math:`\omega_i = 1 / d(x, x_i)`, and an exact
match (distance 0) receives all of the weight.

There is no training objective: "fitting" only stores the data. All the work
happens at prediction time, which costs :math:`O(n_{\text{train}} d)` per query.
Distances are computed in chunks so memory stays bounded. Ties between equally
distant neighbours are broken by training-row order, which makes predictions
deterministic.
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
    check_int,
    check_is_fitted,
    check_regression_targets,
)


def pairwise_distances(
    A: NDArray[np.float64], B: NDArray[np.float64], metric: str = "euclidean"
) -> NDArray[np.float64]:
    """Distance between every row of ``A`` and every row of ``B``.

    Parameters
    ----------
    A : ndarray of shape (n_a, d)
    B : ndarray of shape (n_b, d)
    metric : {"euclidean", "manhattan"}

    Returns
    -------
    ndarray of shape (n_a, n_b)
    """

    if metric == "euclidean":
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b avoids building an
        # (n_a, n_b, d) array; clip tiny negatives caused by rounding.
        squared = (
            np.sum(A**2, axis=1)[:, None]
            + np.sum(B**2, axis=1)[None, :]
            - 2.0 * A @ B.T
        )
        return np.sqrt(np.clip(squared, 0.0, None))
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    raise ValueError(f"Unknown metric: {metric!r}")


class _KNeighborsBase(BaseEstimator):
    """Shared storage, validation, and neighbour search."""

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
        chunk_size: int = 512,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.chunk_size = chunk_size

    def _store(self, X: ArrayLike) -> NDArray[np.float64]:
        check_int(self.n_neighbors, "n_neighbors")
        check_choice(self.weights, "weights", ("uniform", "distance"))
        check_choice(self.metric, "metric", ("euclidean", "manhattan"))
        check_int(self.chunk_size, "chunk_size")
        features = check_features(X)
        if self.n_neighbors > features.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} exceeds the "
                f"{features.shape[0]} training rows"
            )
        self.fit_X_ = features
        self.n_features_in_ = features.shape[1]
        return features

    def kneighbors(
        self, X: ArrayLike, n_neighbors: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Find the nearest training rows for each query row.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
        n_neighbors : int, optional
            Defaults to the fitted ``n_neighbors``.

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors)
            Sorted from nearest to farthest.
        indices : ndarray of shape (n_queries, n_neighbors)
            Row numbers in the training data.
        """

        check_is_fitted(self, "fit_X_")
        queries = check_features(X)
        check_feature_count(self, queries)
        k = (
            self.n_neighbors
            if n_neighbors is None
            else check_int(n_neighbors, "n_neighbors")
        )
        if k > self.fit_X_.shape[0]:
            raise ValueError("n_neighbors exceeds the number of training rows")
        all_distances = np.empty((queries.shape[0], k))
        all_indices = np.empty((queries.shape[0], k), dtype=np.int64)
        for start in range(0, queries.shape[0], self.chunk_size):
            stop = start + self.chunk_size
            distance = pairwise_distances(queries[start:stop], self.fit_X_, self.metric)
            # A stable sort keeps the lower training index first among ties.
            order = np.argsort(distance, axis=1, kind="stable")[:, :k]
            all_indices[start:stop] = order
            all_distances[start:stop] = np.take_along_axis(distance, order, axis=1)
        return all_distances, all_indices

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.weights == "uniform":
            return np.ones_like(distances)
        exact = distances == 0.0
        with np.errstate(divide="ignore"):
            weights = 1.0 / distances
        # Rows with an exact match give that match all of the weight.
        has_exact = exact.any(axis=1)
        weights[has_exact] = exact[has_exact].astype(float)
        return weights


class KNeighborsRegressor(RegressorMixin, _KNeighborsBase):
    """Predict a number as the (weighted) mean of the k nearest targets.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbours :math:`k`.
    weights : {"uniform", "distance"}, default="uniform"
        Equal votes, or votes proportional to inverse distance.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance used to rank neighbours. Standardise features first so that
        no single unit (for example centimetres) dominates the distance.
    chunk_size : int, default=512
        Number of query rows processed at once; controls memory use.

    Attributes
    ----------
    fit_X_ : ndarray of shape (n_train, n_features)
        Stored training features.
    fit_y_ : ndarray of shape (n_train,)
        Stored training targets.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store the training data after validating it."""

        features = self._store(X)
        self.fit_y_ = check_regression_targets(y, features.shape[0])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted neighbour mean for each query row."""

        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        values = self.fit_y_[indices]
        return (weights * values).sum(axis=1) / weights.sum(axis=1)


class KNeighborsClassifier(ClassifierMixin, _KNeighborsBase):
    """Predict a class by (weighted) majority vote of the k nearest rows.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbours :math:`k`. An odd value avoids most two-class ties.
    weights : {"uniform", "distance"}, default="uniform"
        Equal votes, or votes proportional to inverse distance.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance used to rank neighbours.
    chunk_size : int, default=512
        Number of query rows processed at once.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    fit_X_ : ndarray of shape (n_train, n_features)
        Stored training features.
    fit_y_ : ndarray of shape (n_train,)
        Stored training labels encoded as ``0..n_classes-1``.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store the training data and encode the class labels."""

        features = self._store(X)
        self.classes_, self.fit_y_ = check_class_labels(y, features.shape[0])
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return each class's share of the (weighted) neighbour vote."""

        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        votes = np.zeros((indices.shape[0], self.classes_.shape[0]))
        labels = self.fit_y_[indices]
        for k in range(self.classes_.shape[0]):
            votes[:, k] = np.sum(weights * (labels == k), axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the winning class; ties go to the earlier class in ``classes_``."""

        probabilities = self.predict_proba(X)  # checks fitting first
        return self.classes_[np.argmax(probabilities, axis=1)]
