"""Mathematical identities and differential tests for PCA, K-means, DBSCAN."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as TrustedDBSCAN
from sklearn.cluster import KMeans as TrustedKMeans
from sklearn.decomposition import PCA as TrustedPCA

from dsm_project.algorithms.student import DBSCAN, PCA, KMeans

RNG = np.random.default_rng(438)
DATA = RNG.normal(size=(200, 4)) @ RNG.normal(size=(4, 4))


def test_pca_by_hand_on_a_line() -> None:
    # Points on y = x: all variance lies along (1, 1) / sqrt(2).
    X = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.components_[0], [1 / np.sqrt(2), 1 / np.sqrt(2)])
    np.testing.assert_allclose(pca.explained_variance_, [2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pca.transform(X)[:, 0], [-np.sqrt(2), 0, np.sqrt(2)])


def test_pca_identities() -> None:
    pca = PCA().fit(DATA)
    # Orthonormal components.
    np.testing.assert_allclose(
        pca.components_ @ pca.components_.T, np.eye(4), atol=1e-10
    )
    # Eigenvalues sum to the total variance.
    total = np.var(DATA, axis=0, ddof=1).sum()
    assert pca.explained_variance_.sum() == pytest.approx(total)
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)
    # Keeping every component reconstructs the data exactly.
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(DATA)), DATA)


def test_pca_reconstruction_error_equals_discarded_variance() -> None:
    full = PCA().fit(DATA)
    two = PCA(n_components=2).fit(DATA)
    error = two.reconstruction_error(DATA).mean()
    n = DATA.shape[0]
    assert error == pytest.approx(full.explained_variance_[2:].sum() * (n - 1) / n)


def test_pca_variance_share_selects_components() -> None:
    pca = PCA(n_components=0.9).fit(DATA)
    cumulative = np.cumsum(PCA().fit(DATA).explained_variance_ratio_)
    assert pca.n_components_ == int(np.argmax(cumulative >= 0.9)) + 1


def test_pca_matches_trusted_pca_up_to_sign() -> None:
    ours = PCA(3).fit(DATA)
    trusted = TrustedPCA(3).fit(DATA)
    np.testing.assert_allclose(ours.explained_variance_, trusted.explained_variance_)
    for mine, theirs in zip(ours.components_, trusted.components_, strict=True):
        assert abs(mine @ theirs) == pytest.approx(1.0)


def test_kmeans_recovers_separated_blobs() -> None:
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    X = np.vstack([centre + RNG.normal(scale=0.5, size=(50, 2)) for centre in centres])
    model = KMeans(3, random_state=0).fit(X)
    found = model.cluster_centers_[np.argsort(model.cluster_centers_ @ [1.0, 3.0])]
    np.testing.assert_allclose(found, centres, atol=0.3)
    # Every blob lands in a single cluster.
    for block in np.split(model.labels_, 3):
        assert len(set(block)) == 1
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_kmeans_hand_example_and_inertia() -> None:
    X = np.array([[0.0], [2.0], [10.0], [12.0]])
    model = KMeans(2, random_state=0).fit(X)
    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [1.0, 11.0])
    assert model.inertia_ == pytest.approx(4.0)  # four points each 1 away
    assert model.score(X) == pytest.approx(-4.0)


def test_more_restarts_never_hurt() -> None:
    one = KMeans(5, n_init=1, init="random", random_state=3).fit(DATA).inertia_
    many = KMeans(5, n_init=20, init="random", random_state=3).fit(DATA).inertia_
    assert many <= one + 1e-9


def test_kmeans_matches_trusted_inertia() -> None:
    ours = KMeans(4, n_init=20, random_state=0).fit(DATA)
    trusted = TrustedKMeans(4, n_init=20, random_state=0).fit(DATA)
    assert ours.inertia_ == pytest.approx(trusted.inertia_, rel=1e-3)


def test_dbscan_hand_example_with_noise() -> None:
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.5],
            [0.5, 0.0],  # dense group A
            [5.0, 5.0],
            [5.0, 5.5],
            [5.5, 5.0],  # dense group B
            [20.0, 20.0],
        ]  # isolated
    )
    model = DBSCAN(eps=1.0, min_samples=3).fit(X)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1])
    assert model.n_clusters_ == 2
    assert model.noise_fraction_ == pytest.approx(1 / 7)
    np.testing.assert_array_equal(model.predict([[0.2, 0.2], [30.0, 30.0]]), [0, -1])


def test_dbscan_border_points_join_but_do_not_extend_a_cluster() -> None:
    # Row 3 (1.9) is within eps of core row 2 (1.0) but has only two rows in
    # its neighbourhood, so it is a border row. Row 4 (2.95) is 1.05 from
    # row 3, outside eps of everything, so it stays noise.
    X = np.array([[0.0], [0.5], [1.0], [1.9], [2.95]])
    model = DBSCAN(eps=1.0, min_samples=3).fit(X)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2])


@pytest.mark.parametrize(("eps", "min_samples"), [(0.5, 5), (1.0, 4), (2.0, 10)])
def test_dbscan_matches_trusted_labels_exactly(eps: float, min_samples: int) -> None:
    ours = DBSCAN(eps=eps, min_samples=min_samples, chunk_size=37).fit(DATA)
    trusted = TrustedDBSCAN(eps=eps, min_samples=min_samples).fit(DATA)
    np.testing.assert_array_equal(ours.labels_, trusted.labels_)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, trusted.core_sample_indices_
    )
