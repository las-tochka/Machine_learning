import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)

    n = feature_vector.shape[0]
    if n < 2:
        return np.array([]), np.array([]), None, None

    order = np.argsort(feature_vector, kind="mergesort")
    x = feature_vector[order]
    y = target_vector[order]

    diff_mask = x[:-1] != x[1:]
    if not diff_mask.any():
        return np.array([]), np.array([]), None, None

    thresholds = ((x[:-1] + x[1:]) / 2.0)[diff_mask]

    classes = np.unique(y)
    if len(classes) < 2:
        return np.array([]), np.array([]), None, None
    pos_label = classes[-1]
    is_pos = (y == pos_label).astype(np.int64)

    cum_pos = np.concatenate([[0], np.cumsum(is_pos)])
    k = np.arange(1, n)
    left_pos = cum_pos[1:n]
    right_pos = cum_pos[-1] - left_pos
    left_total = k
    right_total = n - k

    p1_left = left_pos / left_total
    p1_right = right_pos / right_total
    H_left = 1.0 - p1_left ** 2 - (1.0 - p1_left) ** 2
    H_right = 1.0 - p1_right ** 2 - (1.0 - p1_right) ** 2
    Q_all = -(left_total / n) * H_left - (right_total / n) * H_right

    Q = Q_all[diff_mask]

    best_idx = int(np.argmax(Q))
    return thresholds, Q, thresholds[best_idx], Q[best_idx]

class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _should_stop(self, sub_y, depth):
        if len(np.unique(sub_y)) == 1:
            return True
        if self._max_depth is not None and depth >= self._max_depth:
            return True
        if self._min_samples_split is not None and len(sub_y) < self._min_samples_split:
            return True
        return False

    def _make_terminal(self, node, sub_y):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if self._should_stop(sub_y, depth):
            self._make_terminal(node, sub_y)
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None

        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
                if np.unique(feature_vector).size < 2:
                    continue
                res = find_best_split(feature_vector, sub_y)
                if res is None or res[2] is None:
                    continue
                _, _, threshold, gini = res
                current_split = feature_vector <= threshold

            elif feature_type == "categorical":
                categories = np.unique(sub_X[:, feature])
                if categories.size < 2:
                    continue

                counts = Counter(sub_X[:, feature])
                pos_label = np.unique(sub_y)[-1]
                clicks = Counter(sub_X[sub_y == pos_label, feature])

                ratio = {}
                for key, cnt in counts.items():
                    c = clicks.get(key, 0)
                    ratio[key] = c / cnt if cnt > 0 else 0.0

                sorted_categories = [k for k, _ in sorted(ratio.items(), key=lambda kv: kv[1])]
                categories_map = {cat: i for i, cat in enumerate(sorted_categories)}

                feature_vector = np.array([categories_map[v] for v in sub_X[:, feature]])
                res = find_best_split(feature_vector, sub_y)
                if res is None or res[2] is None:
                    continue
                _, _, threshold, gini = res
                current_split = feature_vector <= threshold

            else:
                raise ValueError

            if gini_best is None or gini > gini_best:
                gini_best = gini
                feature_best = feature
                split = current_split

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = [cat for cat, idx in categories_map.items()
                                      if idx <= threshold]

        if feature_best is None:
            self._make_terminal(node, sub_y)
            return

        if self._min_samples_leaf is not None:
            if split.sum() < self._min_samples_leaf or (~split).sum() < self._min_samples_leaf:
                self._make_terminal(node, sub_y)
                return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = x[feature] <= node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_node(x, self._tree) for x in X])

    def depth(self):
        def _d(node):
            if node.get("type") == "terminal":
                return 0
            return 1 + max(_d(node["left_child"]), _d(node["right_child"]))
        return _d(self._tree)

def cv_accuracy(make_estimator, X, y, n_splits=5, random_state=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []
    for tr_idx, te_idx in skf.split(X, y):
        est = make_estimator()
        est.fit(X[tr_idx], y[tr_idx])
        scores.append(accuracy_score(y[te_idx], est.predict(X[te_idx])))
    return float(np.mean(scores))