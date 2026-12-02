from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _split_candidates(feature_vector, target_vector):
    order = np.argsort(feature_vector, kind="mergesort")
    sorted_x = np.asarray(feature_vector)[order]
    sorted_y = np.asarray(target_vector)[order]

    boundary = np.flatnonzero(sorted_x[1:] != sorted_x[:-1]) + 1
    if boundary.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty, np.array([], dtype=int)

    left_sizes = boundary
    right_sizes = sorted_x.size - boundary
    left_ones = np.cumsum(sorted_y)[boundary - 1]
    right_ones = np.sum(sorted_y) - left_ones
    left_zeros = left_sizes - left_ones
    right_zeros = right_sizes - right_ones

    left_h = 1.0 - (left_ones / left_sizes) ** 2 - (left_zeros / left_sizes) ** 2
    right_h = 1.0 - (right_ones / right_sizes) ** 2 - (right_zeros / right_sizes) ** 2
    n = sorted_x.size
    ginis = -(left_sizes / n) * left_h - (right_sizes / n) * right_h

    left_values = sorted_x[boundary - 1].astype(float, copy=False)
    right_values = sorted_x[boundary].astype(float, copy=False)
    thresholds = left_values + (right_values - left_values) / 2.0
    return thresholds, ginis, left_sizes


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)
    if feature_vector.ndim != 1 or target_vector.ndim != 1:
        raise ValueError("Single dimension vectors expected")
    if feature_vector.size != target_vector.size:
        raise ValueError("Vectors lengths must be the same")
    if feature_vector.size < 2:
        empty = np.array([], dtype=float)
        return empty, empty, None, -np.inf

    thresholds, ginis, _ = _split_candidates(feature_vector, target_vector)
    if thresholds.size == 0:
        return thresholds, ginis, None, -np.inf

    best_value = np.max(ginis)
    best_index = np.flatnonzero(np.isclose(ginis, best_value, rtol=1e-12, atol=1e-12))[0]
    return thresholds, ginis, thresholds[best_index], ginis[best_index]


class DecisionTree(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(feature_type not in ("real", "categorical") for feature_type in feature_types):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._feature_types = list(feature_types)
        self._max_depth = max_depth
        self._min_samples_split = 2 if min_samples_split is None else min_samples_split
        self._min_samples_leaf = 1 if min_samples_leaf is None else min_samples_leaf
        self._tree = {}

    def get_params(self, deep=True):
        return {
            "feature_types": self.feature_types,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
        }

    def set_params(self, **params):
        unknown = set(params) - set(self.get_params())
        if unknown:
            raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        current = self.get_params()
        current.update(params)
        self.__init__(**current)
        return self

    def _make_leaf(self, sub_y, node):
        node["type"] = "terminal"
        counts = Counter(sub_y)
        node["class"] = min(counts, key=lambda label: (-counts[label], label))

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n_samples = sub_y.size
        if (
            np.all(sub_y == sub_y[0])
            or (self._max_depth is not None and depth >= self._max_depth)
            or n_samples < self._min_samples_split
        ):
            self._make_leaf(sub_y, node)
            return

        feature_best = None
        threshold_best = None
        categories_best = None
        split_best = None
        gini_best = -np.inf

        for feature, feature_type in enumerate(self._feature_types):
            categories_map = None
            if feature_type == "real":
                feature_vector = np.asarray(sub_X[:, feature], dtype=float)
            else:
                counts = Counter(sub_X[:, feature])
                ones = Counter(sub_X[sub_y == 1, feature])
                
                ordered_categories = sorted(
                    counts,
                    key=lambda category: (ones[category] / counts[category], category),
                )
                categories_map = {
                    category: rank for rank, category in enumerate(ordered_categories)
                }
                feature_vector = np.fromiter(
                    (categories_map[value] for value in sub_X[:, feature]),
                    dtype=int,
                    count=n_samples,
                )

            thresholds, ginis, left_sizes = _split_candidates(feature_vector, sub_y)
            if thresholds.size == 0:
                continue

            valid = (
                (left_sizes >= self._min_samples_leaf)
                & ((n_samples - left_sizes) >= self._min_samples_leaf)
            )
            if not np.any(valid):
                continue
            valid_indices = np.flatnonzero(valid)
            valid_ginis = ginis[valid]
            best_valid = valid_indices[
                np.flatnonzero(np.isclose(valid_ginis, np.max(valid_ginis), rtol=1e-12, atol=1e-12))[0]
            ]
            candidate_index = best_valid
            threshold = thresholds[candidate_index]
            gini = ginis[candidate_index]

            if gini > gini_best:
                feature_best = feature
                gini_best = gini
                split_best = feature_vector < threshold
                if feature_type == "real":
                    threshold_best = threshold
                    categories_best = None
                else:
                    threshold_best = None
                    categories_best = [
                        category
                        for category, rank in categories_map.items()
                        if rank < threshold
                    ]

        if feature_best is None:
            self._make_leaf(sub_y, node)
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best
        node["left_child"] = {}
        node["right_child"] = {}

        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        right_mask = ~split_best
        self._fit_node(sub_X[right_mask], sub_y[right_mask], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size:
            raise ValueError("X must be a matrix and y - vector of the same len")
        if X.shape[0] == 0:
            raise ValueError("Can not train tree on empy set")
        if X.shape[1] != len(self._feature_types):
            raise ValueError("Num of features is not equal o feature_types")
        if self._max_depth is not None and self._max_depth < 1:
            raise ValueError("max_depth must be gteater or equal to 1")
        if self._min_samples_split < 2 or self._min_samples_leaf < 1:
            raise ValueError("Incorrect parameteres")

        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        if not self._tree:
            raise ValueError("fit must be called first")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self._feature_types):
            raise ValueError("Incorrect matrix shape")
        return np.array([self._predict_node(x, self._tree) for x in X])
