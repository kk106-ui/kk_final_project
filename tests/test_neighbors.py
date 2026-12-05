"""Hand-computed and differential tests for k-nearest neighbours."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as TrustedClassifier
from sklearn.neighbors import KNeighborsRegressor as TrustedRegressor

from dsm_project.algorithms.student import KNeighborsClassifier, KNeighborsRegressor
from dsm_project.algorithms.student.neighbors import pairwise_distances

POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [5.0, 5.0]])
TARGETS = np.array([1.0, 3.0, 5.0, 100.0])


def test_pairwise_distances_by_hand() -> None:
    distances = pairwise_distances(np.array([[0.0, 0.0]]), POINTS)
    np.testing.assert_allclose(distances, [[0.0, 1.0, 2.0, np.sqrt(50.0)]])
    manhattan = pairwise_distances(np.array([[0.0, 0.0]]), POINTS, "manhattan")
    np.testing.assert_allclose(manhattan, [[0.0, 1.0, 2.0, 10.0]])


def test_regressor_averages_the_nearest_targets() -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit(POINTS, TARGETS)
    # Nearest to (0.1, 0.1) are rows 0 and 1 -> (1 + 3) / 2.
    assert model.predict([[0.1, 0.1]]) == pytest.approx([2.0])
    distances, indices = model.kneighbors([[0.1, 0.1]], n_neighbors=3)
    np.testing.assert_array_equal(indices, [[0, 1, 2]])
    assert np.all(np.diff(distances) >= 0)


def test_distance_weights_and_exact_matches() -> None:
    model = KNeighborsRegressor(n_neighbors=2, weights="distance").fit(POINTS, TARGETS)
    # Query (0.5, 0): distances 0.5 and 0.5 -> equal weights -> mean 2.
    assert model.predict([[0.5, 0.0]]) == pytest.approx([2.0])
    # Query (0.25, 0): weights 1/0.25 = 4 and 1/0.75 = 4/3 -> (4*1 + 4/3*3) / (16/3).
    assert model.predict([[0.25, 0.0]]) == pytest.approx([(4 + 4) / (16 / 3)])
    # An exact training point receives all of the weight.
    assert model.predict([[1.0, 0.0]]) == pytest.approx([3.0])


def test_classifier_votes_and_probabilities() -> None:
    labels = np.array(["a", "a", "b", "b"])
    model = KNeighborsClassifier(n_neighbors=3).fit(POINTS, labels)
    # Nearest three to the origin: rows 0, 1, 2 -> votes a, a, b.
    np.testing.assert_allclose(model.predict_proba([[0.0, 0.0]]), [[2 / 3, 1 / 3]])
    assert model.predict([[0.0, 0.0]])[0] == "a"


def test_ties_are_broken_by_training_order() -> None:
    X = np.array([[1.0], [-1.0], [3.0]])
    model = KNeighborsRegressor(n_neighbors=1).fit(X, [10.0, 20.0, 30.0])
    # Rows 0 and 1 are both at distance 1 from 0; the earlier row wins.
    assert model.predict([[0.0]]) == pytest.approx([10.0])


def test_too_many_neighbours_is_rejected() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        KNeighborsRegressor(n_neighbors=10).fit(POINTS, TARGETS)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_agrees_with_trusted_brute_force_search(weights: str, metric: str) -> None:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 4))
    y = X[:, 0] ** 2 + X[:, 1]
    labels = (y > np.median(y)).astype(int)
    query = rng.normal(size=(50, 4))
    ours = KNeighborsRegressor(
        n_neighbors=7, weights=weights, metric=metric, chunk_size=13
    )
    trusted = TrustedRegressor(
        n_neighbors=7, weights=weights, metric=metric, algorithm="brute"
    )
    np.testing.assert_allclose(
        ours.fit(X, y).predict(query), trusted.fit(X, y).predict(query), atol=1e-10
    )
    ours_c = KNeighborsClassifier(n_neighbors=7, weights=weights, metric=metric)
    trusted_c = TrustedClassifier(
        n_neighbors=7, weights=weights, metric=metric, algorithm="brute"
    )
    np.testing.assert_allclose(
        ours_c.fit(X, labels).predict_proba(query),
        trusted_c.fit(X, labels).predict_proba(query),
        atol=1e-10,
    )
