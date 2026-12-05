r"""K-means clustering with k-means++ initialisation (Lloyd's algorithm).

Objective
---------
Partition the rows into :math:`K` groups with centres
:math:`\mu_1, \dots, \mu_K` that minimise the within-cluster sum of squares
(the *inertia*)

.. math:: J = \sum_{i=1}^n \min_{k} \lVert x_i - \mu_k \rVert_2^2 .

Lloyd's algorithm
-----------------
Alternate two steps, each of which can only lower :math:`J`:

1. **assign** every row to its nearest centre;
2. **update** every centre to the mean of the rows assigned to it.

Stop when the centres move less than ``tol`` (relative to the data's variance)
or after ``max_iter`` rounds. Because :math:`J` never increases and there are
finitely many partitions, the loop always terminates, but only at a *local*
minimum. The algorithm is therefore restarted ``n_init`` times and the run
with the lowest inertia is kept.

k-means++ seeding (Arthur and Vassilvitskii, 2007)
--------------------------------------------------
The first centre is a random row; each next centre is drawn with probability
proportional to the squared distance to the nearest centre chosen so far.
This spreads the starting centres out and gives an
:math:`O(\log K)`-competitive start in expectation.

If a cluster becomes empty, its centre is moved to the row currently farthest
from its own centre, so the algorithm always returns :math:`K` clusters.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import (
    check_choice,
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
    check_random_state,
)


def squared_distances(X: NDArray[np.float64], centres: NDArray[np.float64]) -> NDArray:
    """Squared Euclidean distance from every row to every centre."""

    values = (
        np.sum(X**2, axis=1)[:, None]
        + np.sum(centres**2, axis=1)[None, :]
        - 2.0 * X @ centres.T
    )
    return np.clip(values, 0.0, None)


class KMeans(ClusterMixin, BaseEstimator):
    """Partition rows into ``n_clusters`` groups around their means.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters :math:`K`.
    init : {"k-means++", "random"}, default="k-means++"
        How starting centres are chosen; ``"random"`` picks K distinct rows.
    n_init : int, default=10
        Number of restarts; the lowest-inertia run is kept.
    max_iter : int, default=300
        Maximum Lloyd iterations per restart.
    tol : float, default=1e-4
        Convergence threshold on the squared centre shift, relative to the
        mean feature variance.
    random_state : int or None, default=None
        Seed controlling initialisation.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centres.
    labels_ : ndarray of shape (n_samples,)
        Cluster index of every training row.
    inertia_ : float
        Within-cluster sum of squares of the kept run.
    n_iter_ : int
        Lloyd iterations used by the kept run.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _seed(
        self, X: NDArray[np.float64], k: int, rng: np.random.Generator
    ) -> NDArray:
        n = X.shape[0]
        if self.init == "random":
            return X[rng.choice(n, size=k, replace=False)].copy()
        centres = [X[rng.integers(n)]]
        closest = squared_distances(X, np.asarray(centres))[:, 0]
        for _ in range(1, k):
            total = closest.sum()
            if total == 0.0:  # every row coincides with a centre already
                choice = rng.integers(n)
            else:
                choice = rng.choice(n, p=closest / total)
            centres.append(X[choice])
            closest = np.minimum(
                closest, squared_distances(X, X[choice][None, :])[:, 0]
            )
        return np.asarray(centres)

    def _lloyd(
        self,
        X: NDArray[np.float64],
        centres: NDArray[np.float64],
        threshold: float,
        max_iter: int,
    ) -> tuple[NDArray, NDArray, float, int]:
        k = centres.shape[0]
        iteration = 0
        for iteration in range(1, max_iter + 1):  # noqa: B007 - read after the loop
            distances = squared_distances(X, centres)
            labels = np.argmin(distances, axis=1)
            counts = np.bincount(labels, minlength=k)
            updated = np.zeros_like(centres)
            np.add.at(updated, labels, X)
            for cluster in np.nonzero(counts == 0)[0]:
                # Re-seed an empty cluster at the row worst served right now.
                farthest = int(np.argmax(distances[np.arange(X.shape[0]), labels]))
                updated[cluster] = X[farthest]
                counts[cluster] = 1
                labels[farthest] = cluster
            updated /= counts[:, None]
            shift = float(np.sum((updated - centres) ** 2))
            centres = updated
            if shift <= threshold:
                break
        distances = squared_distances(X, centres)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(X.shape[0]), labels].sum())
        return centres, labels, inertia, iteration

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Run ``n_init`` seeded restarts of Lloyd's algorithm."""

        k = check_int(self.n_clusters, "n_clusters")
        check_choice(self.init, "init", ("k-means++", "random"))
        n_init = check_int(self.n_init, "n_init")
        max_iter = check_int(self.max_iter, "max_iter")
        tol = check_float(self.tol, "tol", minimum=0.0)
        features = check_features(X)
        if k > features.shape[0]:
            raise ValueError(
                f"n_clusters={k} exceeds the {features.shape[0]} rows available"
            )
        rng = check_random_state(self.random_state)
        threshold = tol * float(np.mean(np.var(features, axis=0)))
        best: tuple[NDArray, NDArray, float, int] | None = None
        for _ in range(n_init):
            run = self._lloyd(
                features, self._seed(features, k, rng), threshold, max_iter
            )
            if best is None or run[2] < best[2]:
                best = run
        assert best is not None
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Assign new rows to the nearest fitted centre."""

        return np.argmin(self.transform(X) ** 2, axis=1)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Euclidean distance from each row to each centre."""

        check_is_fitted(self, "cluster_centers_")
        features = check_features(X)
        check_feature_count(self, features)
        return np.sqrt(squared_distances(features, self.cluster_centers_))

    def score(self, X: ArrayLike, y: object = None) -> float:
        """Negative inertia of ``X`` under the fitted centres (higher is better)."""

        distances = self.transform(X) ** 2
        return -float(distances.min(axis=1).sum())
