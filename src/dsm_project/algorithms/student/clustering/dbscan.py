r"""DBSCAN: density-based clustering with explicit noise (Ester et al., 1996).

Definitions
-----------
For a radius :math:`\varepsilon` and a count ``min_samples``:

* the :math:`\varepsilon`-neighbourhood of a row is every row (itself
  included) within distance :math:`\varepsilon`;
* a **core** row has at least ``min_samples`` rows in its neighbourhood;
* a row is **density-reachable** from a core row if a chain of core rows, each
  within :math:`\varepsilon` of the next, links them;
* a **cluster** is a maximal set of rows reachable from one another; a
  **border** row is a non-core row inside some core row's neighbourhood;
* every remaining row is **noise** and receives the label ``-1``.

Algorithm
---------
1. Find every row's neighbourhood (computed in chunks to bound memory).
2. Mark core rows.
3. Visit rows in index order. Each unlabelled core row starts a new cluster,
   which is grown by breadth-first search through core rows; border rows take
   the label of the first cluster that reaches them.

Unlike K-means, DBSCAN does not need the number of clusters, finds clusters of
any shape, and leaves sparse, unusual rows unassigned. That last property is
why the project uses it to flag sessions that do not look like the rest.
"""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import (
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
)
from dsm_project.algorithms.student.clustering.kmeans import squared_distances


def radius_neighbors(
    X: NDArray[np.float64], Y: NDArray[np.float64], eps: float, chunk_size: int = 1024
) -> list[NDArray[np.int64]]:
    """Indices of the rows of ``Y`` within ``eps`` of each row of ``X``."""

    limit = eps**2
    neighbours: list[NDArray[np.int64]] = []
    for start in range(0, X.shape[0], chunk_size):
        block = squared_distances(X[start : start + chunk_size], Y)
        rows, columns = np.nonzero(block <= limit)
        splits = np.searchsorted(rows, np.arange(1, block.shape[0]))
        neighbours.extend(np.split(columns.astype(np.int64), splits))
    return neighbours


class DBSCAN(ClusterMixin, BaseEstimator):
    """Density-based clustering that labels sparse rows as noise (-1).

    Parameters
    ----------
    eps : float, default=0.5
        Neighbourhood radius :math:`\\varepsilon` (in the units of the
        standardised features).
    min_samples : int, default=5
        Rows (including the row itself) needed within ``eps`` to be core.
    chunk_size : int, default=1024
        Rows processed at once when searching neighbourhoods.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each row, ``-1`` for noise.
    core_sample_indices_ : ndarray
        Indices of the core rows.
    components_ : ndarray of shape (n_core, n_features)
        Copies of the core rows (used by ``predict``).
    n_clusters_ : int
        Number of clusters found.
    noise_fraction_ : float
        Share of rows labelled as noise.
    """

    def __init__(
        self, eps: float = 0.5, *, min_samples: int = 5, chunk_size: int = 1024
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.chunk_size = chunk_size

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Find core rows and grow clusters from them."""

        eps = check_float(self.eps, "eps", minimum=0.0, inclusive_minimum=False)
        min_samples = check_int(self.min_samples, "min_samples")
        chunk_size = check_int(self.chunk_size, "chunk_size")
        features = check_features(X)
        neighbours = radius_neighbors(features, features, eps, chunk_size)
        is_core = np.array([len(group) >= min_samples for group in neighbours])

        labels = np.full(features.shape[0], -1, dtype=np.int64)
        cluster = -1
        for start in range(features.shape[0]):
            if labels[start] != -1 or not is_core[start]:
                continue
            cluster += 1
            labels[start] = cluster
            queue = deque([start])
            while queue:
                current = queue.popleft()
                for neighbour in neighbours[current]:
                    if labels[neighbour] == -1:
                        labels[neighbour] = cluster
                        if is_core[neighbour]:
                            queue.append(neighbour)

        self.labels_ = labels
        self.core_sample_indices_ = np.nonzero(is_core)[0]
        self.components_ = features[is_core].copy()
        self._core_labels = labels[is_core]
        self.n_clusters_ = cluster + 1
        self.noise_fraction_ = float(np.mean(labels == -1))
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Label new rows by the nearest core row within ``eps`` (else -1).

        DBSCAN itself only labels the rows it was fitted on; this extension
        applies the same "within eps of a core row" rule to new sessions,
        which is how the product would flag an unusual incoming session.
        """

        check_is_fitted(self, "labels_")
        features = check_features(X)
        check_feature_count(self, features)
        labels = np.full(features.shape[0], -1, dtype=np.int64)
        if self.components_.shape[0] == 0:
            return labels
        for start in range(0, features.shape[0], self.chunk_size):
            block = squared_distances(
                features[start : start + self.chunk_size], self.components_
            )
            nearest = np.argmin(block, axis=1)
            close = block[np.arange(block.shape[0]), nearest] <= self.eps**2
            chunk = labels[start : start + self.chunk_size]
            chunk[close] = self._core_labels[nearest[close]]
        return labels
