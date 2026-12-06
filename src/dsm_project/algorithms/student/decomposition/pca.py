r"""Principal component analysis via the singular value decomposition.

Goal
----
Find orthonormal directions :math:`v_1, v_2, \dots` along which the centred
data vary the most. The first direction solves

.. math:: v_1 = \arg\max_{\lVert v \rVert = 1} \frac{1}{n-1}\sum_i
          \big(v^\top (x_i - \bar x)\big)^2 ,

and each later direction does the same subject to being orthogonal to the
earlier ones. Equivalently, the :math:`v_k` are the eigenvectors of the sample
covariance :math:`S = \frac{1}{n-1} X_c^\top X_c` with eigenvalues
:math:`\lambda_1 \ge \lambda_2 \ge \dots` (the explained variances).

Computation
-----------
Rather than forming :math:`S`, take the thin SVD of the centred data,
:math:`X_c = U \Sigma V^\top`. Then the rows of :math:`V^\top` are the principal
directions and :math:`\lambda_k = \sigma_k^2 / (n - 1)`. This is more accurate
than an eigen-decomposition of :math:`S` because it never squares the data.

Each component's sign is arbitrary (:math:`v` and :math:`-v` are equally
valid), so the sign is fixed to make the largest-magnitude loading positive;
that keeps results reproducible across runs and platforms.

Identities used in the tests
----------------------------
* :math:`\sum_k \lambda_k` over all components equals the total variance
  :math:`\operatorname{tr}(S)`.
* With all components kept, ``inverse_transform(transform(X))`` returns ``X``.
* The mean squared reconstruction error with :math:`q` components equals the
  sum of the discarded eigenvalues times :math:`(n-1)/n`.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student._validation import (
    check_feature_count,
    check_features,
    check_float,
    check_int,
    check_is_fitted,
)


class PCA(TransformerMixin, BaseEstimator):
    """Linear dimensionality reduction onto the directions of largest variance.

    Parameters
    ----------
    n_components : int, float, or None, default=None
        * ``int``: keep exactly this many components;
        * ``float`` in (0, 1): keep the fewest components whose explained
          variance ratios sum to at least this share;
        * ``None``: keep ``min(n_samples, n_features)`` components.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Per-feature mean subtracted before projecting.
    components_ : ndarray of shape (n_components_, n_features)
        Principal directions (rows), unit length and mutually orthogonal.
    explained_variance_ : ndarray of shape (n_components_,)
        Variance of the data along each component (eigenvalues of :math:`S`).
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Share of the total variance explained by each component.
    singular_values_ : ndarray of shape (n_components_,)
        Corresponding singular values of the centred data.
    n_components_ : int
        Number of components kept.
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        self.n_components = n_components

    def _resolve(self, ratios: NDArray[np.float64], limit: int) -> int:
        choice = self.n_components
        if choice is None:
            return limit
        if isinstance(choice, bool):
            raise ValueError("n_components must be an int, a float in (0, 1), or None")
        if isinstance(choice, int | np.integer):
            count = check_int(choice, "n_components")
            if count > limit:
                raise ValueError(
                    f"n_components={count} exceeds min(n_samples, n_features)={limit}"
                )
            return count
        share = check_float(
            choice,
            "n_components",
            minimum=0.0,
            maximum=1.0,
            inclusive_minimum=False,
            inclusive_maximum=False,
        )
        return int(np.searchsorted(np.cumsum(ratios), share - 1e-12) + 1)

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Compute the principal directions of ``X`` (``y`` is ignored)."""

        features = check_features(X, min_samples=2)
        n_samples, n_features = features.shape
        self.mean_ = features.mean(axis=0)
        centred = features - self.mean_
        _, singular, vt = np.linalg.svd(centred, full_matrices=False)
        # Deterministic sign: largest-magnitude loading of each component > 0.
        signs = np.sign(vt[np.arange(vt.shape[0]), np.argmax(np.abs(vt), axis=1)])
        signs[signs == 0] = 1.0
        vt = vt * signs[:, None]
        variance = singular**2 / (n_samples - 1)
        total = variance.sum()
        ratios = variance / total if total > 0 else np.zeros_like(variance)
        count = self._resolve(ratios, min(n_samples, n_features))
        self.components_ = vt[:count]
        self.explained_variance_ = variance[:count]
        self.explained_variance_ratio_ = ratios[:count]
        self.singular_values_ = singular[:count]
        self.n_components_ = count
        self.n_features_in_ = n_features
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project rows onto the components: :math:`(x - \\bar x) V_q`."""

        check_is_fitted(self, "components_")
        features = check_features(X)
        check_feature_count(self, features)
        return (features - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Map component scores back to the original feature space."""

        check_is_fitted(self, "components_")
        scores = check_features(Z, name="Z")
        if scores.shape[1] != self.n_components_:
            raise ValueError(
                f"Z has {scores.shape[1]} columns but PCA kept {self.n_components_}"
            )
        return scores @ self.components_ + self.mean_

    def reconstruction_error(self, X: ArrayLike) -> NDArray[np.float64]:
        """Squared distance between each row and its PCA reconstruction.

        Large values flag rows that the low-dimensional summary describes
        poorly, which makes this a simple anomaly score.
        """

        features = check_features(X)
        rebuilt = self.inverse_transform(self.transform(features))
        return np.sum((features - rebuilt) ** 2, axis=1)
