"""Hand-checkable splits, structural limits, and differential tests for trees,
random forests, and gradient boosting."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor as TrustedBoosting
from sklearn.ensemble import RandomForestRegressor as TrustedForest
from sklearn.tree import DecisionTreeClassifier as TrustedTreeClassifier
from sklearn.tree import DecisionTreeRegressor as TrustedTreeRegressor

from dsm_project.algorithms.student import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.trees import BinMapper


def test_single_split_is_hand_computable() -> None:
    # Two flat groups: the best threshold is halfway between 3 and 10.
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    assert tree.tree_.feature[0] == 0
    assert tree.tree_.threshold[0] == pytest.approx(6.5)
    np.testing.assert_allclose(
        tree.predict([[0.0], [6.4], [6.6], [99.0]]), [1, 1, 5, 5]
    )
    # Root impurity is the target variance: mean((y - 3)^2) = 4.
    assert tree.tree_.impurity[0] == pytest.approx(4.0)
    assert tree.get_n_leaves() == 2


def test_gini_split_and_leaf_probabilities_by_hand() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    # Root Gini = 1 - (0.5^2 + 0.5^2) = 0.5, both children pure.
    assert tree.tree_.impurity[0] == pytest.approx(0.5)
    assert tree.tree_.threshold[0] == pytest.approx(1.5)
    np.testing.assert_allclose(tree.predict_proba([[0.5], [2.5]]), [[1, 0], [0, 1]])
    entropy = DecisionTreeClassifier(criterion="entropy", max_depth=1).fit(X, y)
    assert entropy.tree_.impurity[0] == pytest.approx(1.0)  # log2(2)


def test_tree_chooses_the_informative_feature() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = np.where(X[:, 2] > 0.3, 10.0, -10.0)
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    assert tree.tree_.feature[0] == 2
    np.testing.assert_allclose(tree.feature_importances_, [0, 0, 1])


def test_structural_limits_are_respected() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=10).fit(X, y)
    assert tree.get_depth() <= 4
    leaves = tree.tree_.feature < 0
    assert tree.tree_.n_node_samples[leaves].min() >= 10
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    assert "if x[" in tree.describe(max_depth=1)


def test_unlimited_tree_interpolates_training_data() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    y = rng.normal(size=100)
    tree = DecisionTreeRegressor().fit(X, y)
    np.testing.assert_allclose(tree.predict(X), y)


def test_bin_mapper_is_exact_for_few_distinct_values() -> None:
    X = np.array([[1.0], [1.0], [2.0], [4.0]])
    mapper = BinMapper().fit(X)
    np.testing.assert_allclose(mapper.thresholds_[0], [1.5, 3.0])
    np.testing.assert_array_equal(mapper.transform(X)[:, 0], [0, 0, 1, 2])


@pytest.mark.parametrize("depth", [2, 5, 7])
def test_regression_tree_matches_trusted_cart(depth) -> None:
    # Continuous features avoid exact ties, so both implementations must make
    # the same split at every node. max_bins above the row count keeps every
    # distinct value as a candidate threshold (exact CART search).
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(400, 3))
    y = 4 * X[:, 0] + np.sin(6 * X[:, 1]) + rng.normal(scale=0.1, size=400)
    ours = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=3, max_bins=512)
    ours.fit(X, y)
    trusted = TrustedTreeRegressor(max_depth=depth, min_samples_leaf=3, random_state=0)
    trusted.fit(X, y)
    # Same structure, same split features, same leaf values. Thresholds agree
    # to float32 precision because scikit-learn stores them as float32.
    assert ours.tree_.node_count == trusted.tree_.node_count
    internal = ours.tree_.feature >= 0
    np.testing.assert_array_equal(
        ours.tree_.feature[internal], trusted.tree_.feature[internal]
    )
    np.testing.assert_allclose(
        ours.tree_.threshold[internal], trusted.tree_.threshold[internal], atol=1e-6
    )
    np.testing.assert_allclose(ours.predict(X), trusted.predict(X), atol=1e-10)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_classification_tree_matches_trusted_cart(criterion: str) -> None:
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(400, 3))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1], [0.5, 1.0])
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=4, max_bins=512)
    ours.fit(X, y)
    trusted = TrustedTreeClassifier(criterion=criterion, max_depth=4, random_state=0)
    trusted.fit(X, y)
    query = rng.uniform(size=(200, 3))
    np.testing.assert_allclose(
        ours.predict_proba(query), trusted.predict_proba(query), atol=1e-10
    )


def test_forest_of_one_unbootstrapped_tree_equals_a_tree() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 3))
    y = X[:, 0] * X[:, 1]
    forest = RandomForestRegressor(
        n_estimators=1, bootstrap=False, max_features=None, max_depth=5, random_state=0
    ).fit(X, y)
    tree = DecisionTreeRegressor(max_depth=5).fit(X, y)
    np.testing.assert_allclose(forest.predict(X), tree.predict(X))


def test_forest_reduces_variance_compared_with_one_deep_tree() -> None:
    rng = np.random.default_rng(6)
    X = rng.uniform(-2, 2, size=(400, 2))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(scale=0.4, size=400)
    test_x = rng.uniform(-2, 2, size=(400, 2))
    test_y = np.sin(2 * test_x[:, 0]) + 0.5 * test_x[:, 1]
    tree_error = np.mean(
        (DecisionTreeRegressor().fit(X, y).predict(test_x) - test_y) ** 2
    )
    forest = RandomForestRegressor(n_estimators=40, random_state=0, oob_score=True)
    forest_error = np.mean((forest.fit(X, y).predict(test_x) - test_y) ** 2)
    assert forest_error < 0.7 * tree_error
    assert 0.0 < forest.oob_score_ < 1.0
    assert np.isnan(forest.oob_prediction_).sum() == 0


def test_forest_is_comparable_to_trusted_forest() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(size=(500, 4))
    y = 3 * X[:, 0] + 2 * np.sin(5 * X[:, 1]) + rng.normal(scale=0.2, size=500)
    query = rng.uniform(size=(300, 4))
    truth = 3 * query[:, 0] + 2 * np.sin(5 * query[:, 1])
    ours = RandomForestRegressor(n_estimators=50, max_features=0.5, random_state=0)
    trusted = TrustedForest(n_estimators=50, max_features=0.5, random_state=0)
    ours_error = np.mean((ours.fit(X, y).predict(query) - truth) ** 2)
    trusted_error = np.mean((trusted.fit(X, y).predict(query) - truth) ** 2)
    # Different random streams, same algorithm: errors should be close.
    assert ours_error == pytest.approx(trusted_error, rel=0.2)


def test_forest_classifier_probabilities_and_oob() -> None:
    rng = np.random.default_rng(8)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    forest = RandomForestClassifier(n_estimators=30, oob_score=True, random_state=0)
    forest.fit(X, y)
    assert forest.oob_score_ > 0.85
    np.testing.assert_allclose(forest.predict_proba(X).sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="bootstrap"):
        RandomForestClassifier(oob_score=True, bootstrap=False).fit(X, y)


def test_one_boosting_round_is_mean_plus_scaled_residual_tree() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(100, 2))
    y = 3 * X[:, 0] + rng.normal(size=100)
    boosted = GradientBoostingRegressor(n_estimators=1, learning_rate=0.5, max_depth=2)
    boosted.fit(X, y)
    residual_tree = DecisionTreeRegressor(max_depth=2).fit(X, y - y.mean())
    expected = y.mean() + 0.5 * residual_tree.predict(X)
    np.testing.assert_allclose(boosted.predict(X), expected)
    assert boosted.init_ == pytest.approx(y.mean())


def test_boosting_training_loss_decreases_and_stages_agree() -> None:
    rng = np.random.default_rng(10)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] ** 2 + X[:, 1]
    model = GradientBoostingRegressor(n_estimators=50, learning_rate=0.2).fit(X, y)
    assert np.all(np.diff(model.train_score_) <= 1e-12)
    stages = list(model.staged_predict(X))
    assert len(stages) == 50
    np.testing.assert_allclose(stages[-1], model.predict(X))


def test_boosting_early_stopping_keeps_the_best_round() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 2))
    y = X[:, 0] + rng.normal(scale=1.0, size=300)
    model = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.3,
        max_depth=4,
        n_iter_no_change=5,
        random_state=0,
    ).fit(X, y)
    assert model.n_estimators_ < 500
    assert model.n_estimators_ == int(np.argmin(model.validation_score_)) + 1


def test_boosting_matches_trusted_implementation() -> None:
    rng = np.random.default_rng(12)
    X = rng.uniform(size=(400, 3))
    y = 5 * X[:, 0] * X[:, 1] + np.cos(4 * X[:, 2]) + rng.normal(scale=0.05, size=400)
    ours = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, max_bins=512
    )
    trusted = TrustedBoosting(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0
    )
    # Continuous features, no subsampling: the algorithms are identical, so the
    # fitted values agree (evaluated on the training rows, away from the
    # float32-rounded thresholds scikit-learn stores).
    np.testing.assert_allclose(
        ours.fit(X, y).predict(X), trusted.fit(X, y).predict(X), atol=1e-8
    )
