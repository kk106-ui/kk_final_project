r"""Classification and regression trees (CART).

How a tree is grown
-------------------
A tree recursively splits the training rows with questions of the form
":math:`x_j \le t`?". At a node holding rows :math:`S` it searches every
feature :math:`j` and threshold :math:`t` for the split into
:math:`S_L = \{i : x_{ij} \le t\}` and :math:`S_R = S \setminus S_L` that
minimises the weighted child impurity

.. math::
    G(j, t) = \frac{|S_L|}{|S|} H(S_L) + \frac{|S_R|}{|S|} H(S_R).

The impurity :math:`H` is

* **squared error** (regression): :math:`H(S) = \frac{1}{|S|}\sum_{i\in S}
  (y_i - \bar y_S)^2`, the variance of the targets in the node;
* **Gini** (classification): :math:`H(S) = 1 - \sum_k p_k^2`;
* **entropy** (classification): :math:`H(S) = -\sum_k p_k \log_2 p_k`,

where :math:`p_k` is the share of class :math:`k` in the node. Growth stops
when a node is pure, reaches ``max_depth``, has fewer than
``min_samples_split`` rows, or no split leaves ``min_samples_leaf`` rows on
both sides. A leaf predicts the mean target (regression) or the class shares
(classification) of its training rows.

Implementation notes
--------------------
Candidate thresholds are the midpoints between consecutive distinct values of
a feature. Each feature is mapped once to integer bins (one bin per distinct
value when there are at most ``max_bins`` of them, which holds for every
feature in this project, so the search is exact). At every node, histograms
of counts and target sums are built for all features with one ``bincount``
call, and cumulative sums give the impurity of *every* candidate split at
once. The chosen threshold is placed halfway between the largest value that
goes left and the smallest value that goes right, as in the classic algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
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

_PURE = 1e-12


class BinMapper:
    """Map each feature to integer bins separated by candidate thresholds.

    Parameters
    ----------
    max_bins : int, default=256
        Upper limit on bins per feature. Features with more distinct values
        fall back to quantile thresholds.
    """

    def __init__(self, max_bins: int = 256) -> None:
        self.max_bins = max_bins

    def fit(self, X: NDArray[np.float64]) -> Self:
        """Choose the thresholds of every feature."""

        thresholds = []
        for column in X.T:
            unique = np.unique(column)
            if unique.shape[0] <= self.max_bins:
                edges = (unique[:-1] + unique[1:]) / 2.0
            else:
                levels = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
                edges = np.unique(np.quantile(column, levels))
            thresholds.append(edges)
        self.thresholds_ = thresholds
        self.n_bins_ = max(edges.shape[0] for edges in thresholds) + 1
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return the bin index of every value (number of thresholds below it)."""

        binned = np.empty(X.shape, dtype=np.int64)
        for j, edges in enumerate(self.thresholds_):
            binned[:, j] = np.searchsorted(edges, X[:, j], side="left")
        return binned


@dataclass
class Tree:
    """Array representation of a fitted tree (node 0 is the root).

    ``feature[node] == -1`` marks a leaf. ``value[node]`` holds the leaf mean
    (shape ``(1,)``) for regression or class shares for classification.
    """

    feature: NDArray[np.int64]
    threshold: NDArray[np.float64]
    left: NDArray[np.int64]
    right: NDArray[np.int64]
    value: NDArray[np.float64]
    n_node_samples: NDArray[np.int64]
    impurity: NDArray[np.float64]
    depth: NDArray[np.int64]

    @property
    def node_count(self) -> int:
        return int(self.feature.shape[0])

    def apply(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return the index of the leaf that each row lands in."""

        node = np.zeros(X.shape[0], dtype=np.int64)
        active = np.nonzero(self.feature[node] >= 0)[0]
        while active.size:
            current = node[active]
            features = self.feature[current]
            go_left = X[active, features] <= self.threshold[current]
            node[active] = np.where(go_left, self.left[current], self.right[current])
            active = active[self.feature[node[active]] >= 0]
        return node


class TreeBuilder:
    """Grow one CART tree; shared by single trees and the ensembles.

    Parameters
    ----------
    criterion : {"squared_error", "gini", "entropy"}
    max_depth : int or None
    min_samples_split, min_samples_leaf : int
    min_impurity_decrease : float
    max_features : int
        Number of features examined at each node (random subset when smaller
        than the number of features).
    n_classes : int
        0 for regression, otherwise the number of classes.
    rng : numpy.random.Generator
        Source of randomness for the feature subsets.
    """

    def __init__(
        self,
        *,
        criterion: str,
        max_depth: int | None,
        min_samples_split: int,
        min_samples_leaf: int,
        min_impurity_decrease: float,
        max_features: int,
        n_classes: int,
        rng: np.random.Generator,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.n_classes = n_classes
        self.rng = rng

    # ----- impurity helpers ------------------------------------------------
    def _class_impurity(self, counts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Impurity from class counts along the last axis."""

        totals = counts.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            shares = np.where(totals > 0, counts / totals, 0.0)
            if self.criterion == "gini":
                return 1.0 - np.sum(shares**2, axis=-1)
            logs = np.where(shares > 0, np.log2(np.where(shares > 0, shares, 1.0)), 0.0)
            return -np.sum(shares * logs, axis=-1)

    def _node_impurity(self, y: NDArray) -> float:
        if self.n_classes == 0:
            return float(np.mean((y - y.mean()) ** 2))
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        return float(self._class_impurity(counts))

    def _node_value(self, y: NDArray) -> NDArray[np.float64]:
        if self.n_classes == 0:
            return np.array([float(y.mean())])
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        return counts / counts.sum()

    # ----- split search ----------------------------------------------------
    def _evaluate(
        self,
        binned: NDArray[np.int64],
        y: NDArray,
        features: NDArray[np.int64],
        n_bins: int,
    ) -> tuple[int, int, float] | None:
        """Best (feature, bin, child impurity) among ``features``, or None."""

        n = y.shape[0]
        f = features.shape[0]
        columns = binned[:, features] + np.arange(f) * n_bins
        if self.n_classes == 0:
            flat = columns.ravel()
            centred = y - y.mean()  # centring improves floating-point accuracy
            repeated = np.repeat(centred, f)
            size = f * n_bins
            counts = np.bincount(flat, minlength=size).reshape(f, n_bins)
            sums = np.bincount(flat, weights=repeated, minlength=size).reshape(
                f, n_bins
            )
            squares = np.bincount(flat, weights=repeated**2, minlength=size).reshape(
                f, n_bins
            )
            left_n = np.cumsum(counts, axis=1)[:, :-1].astype(float)
            left_s = np.cumsum(sums, axis=1)[:, :-1]
            left_q = np.cumsum(squares, axis=1)[:, :-1]
            right_n = n - left_n
            right_s = sums.sum(axis=1, keepdims=True) - left_s
            right_q = squares.sum(axis=1, keepdims=True) - left_q
            with np.errstate(divide="ignore", invalid="ignore"):
                left_sse = left_q - np.where(left_n > 0, left_s**2 / left_n, 0.0)
                right_sse = right_q - np.where(right_n > 0, right_s**2 / right_n, 0.0)
            child = (left_sse + right_sse) / n
        else:
            k = self.n_classes
            flat = (columns * k + y[:, None]).ravel()
            counts = np.bincount(flat, minlength=f * n_bins * k).reshape(f, n_bins, k)
            left_counts = np.cumsum(counts, axis=1)[:, :-1, :].astype(float)
            right_counts = counts.sum(axis=1, keepdims=True) - left_counts
            left_n = left_counts.sum(axis=2)
            right_n = right_counts.sum(axis=2)
            child = (
                left_n * self._class_impurity(left_counts)
                + right_n * self._class_impurity(right_counts)
            ) / n
        valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
        if not valid.any():
            return None
        child = np.where(valid, child, np.inf)
        position = int(np.argmin(child))
        feature_slot, bin_index = divmod(position, n_bins - 1)
        return int(features[feature_slot]), bin_index, float(child.flat[position])

    def _best_split(
        self, binned: NDArray[np.int64], y: NDArray, n_bins: int
    ) -> tuple[int, int, float] | None:
        n_features = binned.shape[1]
        if self.max_features >= n_features:
            return self._evaluate(binned, y, np.arange(n_features), n_bins)
        order = self.rng.permutation(n_features)
        found = self._evaluate(binned, y, order[: self.max_features], n_bins)
        if found is None:
            # Like the classic algorithm, keep looking at further features
            # rather than give up on a node that can still be split.
            found = self._evaluate(binned, y, order[self.max_features :], n_bins)
        return found

    # ----- tree growth -----------------------------------------------------
    def build(
        self,
        X: NDArray[np.float64],
        binned: NDArray[np.int64],
        n_bins: int,
        y: NDArray,
        rows: NDArray[np.int64],
    ) -> tuple[Tree, NDArray[np.float64]]:
        """Grow a tree on ``rows`` (duplicates allowed, as in a bootstrap).

        Returns
        -------
        tree : Tree
        importances : ndarray of shape (n_features,)
            Total weighted impurity decrease contributed by each feature.
        """

        n_total = rows.shape[0]
        nodes: dict[str, list] = {
            key: []
            for key in (
                "feature",
                "threshold",
                "left",
                "right",
                "value",
                "n_node_samples",
                "impurity",
                "depth",
            )
        }
        importances = np.zeros(X.shape[1])
        stack: list[tuple[NDArray[np.int64], int, int, bool]] = [(rows, 0, -1, True)]
        while stack:
            node_rows, depth, parent, is_left = stack.pop()
            node_id = len(nodes["feature"])
            if parent >= 0:
                nodes["left" if is_left else "right"][parent] = node_id
            y_node = y[node_rows]
            impurity = self._node_impurity(y_node)
            n_node = node_rows.shape[0]
            nodes["value"].append(self._node_value(y_node))
            nodes["impurity"].append(impurity)
            nodes["n_node_samples"].append(n_node)
            nodes["depth"].append(depth)
            nodes["feature"].append(-1)
            nodes["threshold"].append(np.nan)
            nodes["left"].append(-1)
            nodes["right"].append(-1)

            can_split = (
                impurity > _PURE
                and n_node >= self.min_samples_split
                and n_node >= 2 * self.min_samples_leaf
                and (self.max_depth is None or depth < self.max_depth)
            )
            if not can_split:
                continue
            split = self._best_split(binned[node_rows], y_node, n_bins)
            if split is None:
                continue
            feature, bin_index, child_impurity = split
            decrease = n_node / n_total * (impurity - child_impurity)
            if decrease < self.min_impurity_decrease or impurity - child_impurity <= 0:
                continue
            goes_left = binned[node_rows, feature] <= bin_index
            values = X[node_rows, feature]
            threshold = (values[goes_left].max() + values[~goes_left].min()) / 2.0
            if threshold >= values[~goes_left].min():  # guard against rounding
                threshold = values[goes_left].max()
            nodes["feature"][node_id] = feature
            nodes["threshold"][node_id] = threshold
            importances[feature] += n_node * (impurity - child_impurity)
            # Push right first so the left child is processed (and numbered) first.
            stack.append((node_rows[~goes_left], depth + 1, node_id, False))
            stack.append((node_rows[goes_left], depth + 1, node_id, True))

        tree = Tree(
            feature=np.asarray(nodes["feature"], dtype=np.int64),
            threshold=np.asarray(nodes["threshold"], dtype=float),
            left=np.asarray(nodes["left"], dtype=np.int64),
            right=np.asarray(nodes["right"], dtype=np.int64),
            value=np.vstack(nodes["value"]),
            n_node_samples=np.asarray(nodes["n_node_samples"], dtype=np.int64),
            impurity=np.asarray(nodes["impurity"], dtype=float),
            depth=np.asarray(nodes["depth"], dtype=np.int64),
        )
        return tree, importances


def resolve_max_features(
    max_features: int | float | str | None, n_features: int
) -> int:
    """Translate the ``max_features`` hyperparameter into a feature count."""

    if max_features is None:
        return n_features
    if isinstance(max_features, str):
        choice = check_choice(max_features, "max_features", ("sqrt", "log2"))
        size = np.sqrt(n_features) if choice == "sqrt" else np.log2(n_features)
        return max(1, int(size))
    if isinstance(max_features, bool):
        raise ValueError("max_features must be an int, float, 'sqrt', 'log2', or None")
    if isinstance(max_features, int | np.integer):
        return min(check_int(max_features, "max_features"), n_features)
    fraction = check_float(
        max_features, "max_features", minimum=0.0, maximum=1.0, inclusive_minimum=False
    )
    return max(1, int(fraction * n_features))


class _BaseDecisionTree(BaseEstimator):
    """Validation, fitting, and inspection shared by both tree types."""

    _criteria: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        criterion: str,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    def _builder(
        self, n_features: int, n_classes: int, rng: np.random.Generator
    ) -> TreeBuilder:
        check_choice(self.criterion, "criterion", self._criteria)
        max_depth = (
            None if self.max_depth is None else check_int(self.max_depth, "max_depth")
        )
        return TreeBuilder(
            criterion=self.criterion,
            max_depth=max_depth,
            min_samples_split=check_int(
                self.min_samples_split, "min_samples_split", minimum=2
            ),
            min_samples_leaf=check_int(self.min_samples_leaf, "min_samples_leaf"),
            min_impurity_decrease=check_float(
                self.min_impurity_decrease, "min_impurity_decrease", minimum=0.0
            ),
            max_features=resolve_max_features(self.max_features, n_features),
            n_classes=n_classes,
            rng=rng,
        )

    def _fit_tree(
        self,
        X: NDArray[np.float64],
        y: NDArray,
        n_classes: int,
        *,
        binned: NDArray[np.int64] | None = None,
        n_bins: int | None = None,
        rows: NDArray[np.int64] | None = None,
    ) -> Self:
        """Grow the tree; ensembles pass pre-binned data and bootstrap rows."""

        rng = check_random_state(self.random_state)
        if binned is None or n_bins is None:
            mapper = BinMapper(check_int(self.max_bins, "max_bins", minimum=2)).fit(X)
            binned, n_bins = mapper.transform(X), mapper.n_bins_
        if rows is None:
            rows = np.arange(X.shape[0])
        builder = self._builder(X.shape[1], n_classes, rng)
        self.tree_, importances = builder.build(X, binned, n_bins, y, rows)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = X.shape[1]
        return self

    def apply(self, X: ArrayLike) -> NDArray[np.int64]:
        """Return the leaf index reached by each row."""

        check_is_fitted(self, "tree_")
        features = check_features(X)
        check_feature_count(self, features)
        return self.tree_.apply(features)

    def get_depth(self) -> int:
        """Length of the longest root-to-leaf path."""

        check_is_fitted(self, "tree_")
        return int(self.tree_.depth.max())

    def get_n_leaves(self) -> int:
        """Number of leaves."""

        check_is_fitted(self, "tree_")
        return int(np.sum(self.tree_.feature < 0))

    def describe(
        self, feature_names: list[str] | None = None, max_depth: int = 2
    ) -> str:
        """Readable outline of the top of the tree, for notebooks.

        Parameters
        ----------
        feature_names : list of str, optional
            Names used instead of ``x[j]``.
        max_depth : int, default=2
            Deepest level printed.
        """

        check_is_fitted(self, "tree_")
        tree = self.tree_
        names = feature_names or [f"x[{j}]" for j in range(self.n_features_in_)]
        lines: list[str] = []

        def leaf_text(node: int) -> str:
            value = tree.value[node]
            if value.shape[0] == 1:
                return f"predict {value[0]:.1f}"
            return "class shares " + ", ".join(f"{share:.2f}" for share in value)

        def walk(node: int, indent: str) -> None:
            samples = tree.n_node_samples[node]
            if tree.feature[node] < 0 or tree.depth[node] >= max_depth:
                suffix = "" if tree.feature[node] < 0 else " ..."
                lines.append(f"{indent}{leaf_text(node)} (n={samples}){suffix}")
                return
            name = names[tree.feature[node]]
            threshold = tree.threshold[node]
            lines.append(f"{indent}if {name} <= {threshold:g}:  (n={samples})")
            walk(int(tree.left[node]), indent + "    ")
            lines.append(f"{indent}else:  # {name} > {threshold:g}")
            walk(int(tree.right[node]), indent + "    ")

        walk(0, "")
        return "\n".join(lines)


class DecisionTreeRegressor(RegressorMixin, _BaseDecisionTree):
    """CART regression tree: piecewise-constant predictions.

    Parameters
    ----------
    criterion : {"squared_error"}, default="squared_error"
        Split quality; minimising squared error makes each leaf predict a mean.
    max_depth : int or None, default=None
        Deepest allowed level; ``None`` grows until other limits apply.
    min_samples_split : int, default=2
        A node needs at least this many rows to be split.
    min_samples_leaf : int, default=1
        Each child must keep at least this many rows.
    min_impurity_decrease : float, default=0.0
        A split must reduce the size-weighted impurity by at least this much.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Features tried at each node; fewer than all makes the tree random.
    max_bins : int, default=256
        Maximum candidate thresholds per feature (exact below this limit).
    random_state : int or None, default=None
        Seed for the feature subsets.

    Attributes
    ----------
    tree_ : Tree
        Fitted node arrays.
    feature_importances_ : ndarray of shape (n_features,)
        Share of the total impurity reduction credited to each feature.
    n_features_in_ : int
        Number of columns seen during ``fit``.
    """

    _criteria = ("squared_error",)

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            max_bins=max_bins,
            random_state=random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the regression tree on the training data."""

        features = check_features(X)
        targets = check_regression_targets(y, features.shape[0])
        return self._fit_tree(features, targets, n_classes=0)

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the mean training target of the leaf each row falls in."""

        leaves = self.apply(X)
        return self.tree_.value[leaves, 0]


class DecisionTreeClassifier(ClassifierMixin, _BaseDecisionTree):
    """CART classification tree.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Node impurity used to score splits.
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease,
    max_features, max_bins, random_state
        As in :class:`DecisionTreeRegressor`.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    tree_ : Tree
        Fitted node arrays; leaf values are class shares.
    feature_importances_ : ndarray of shape (n_features,)
        Share of the total impurity reduction credited to each feature.
    """

    _criteria = ("gini", "entropy")

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        max_bins: int = 256,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            max_bins=max_bins,
            random_state=random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the classification tree on the training data."""

        features = check_features(X)
        self.classes_, encoded = check_class_labels(y, features.shape[0])
        return self._fit_tree(features, encoded, n_classes=self.classes_.shape[0])

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the class shares of the leaf each row falls in."""

        leaves = self.apply(X)
        return self.tree_.value[leaves]

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the majority class of the leaf each row falls in."""

        probabilities = self.predict_proba(X)  # checks fitting first
        return self.classes_[np.argmax(probabilities, axis=1)]
