import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

from src.stacking_dev import meta_inputs, transformed_sizes


class SeenRows(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.train_ids_ = set(X.index)
        return self

    def predict_proba(self, X):
        seen = X.index.isin(self.train_ids_).astype(float)
        return np.column_stack([1 - seen, seen])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def test_meta_inputs_exclude_every_predicted_row():
    X = pd.DataFrame({"x": np.arange(40)}, index=np.arange(100, 140))
    y = np.tile([0, 1], 16)
    inner = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X.iloc[:32], y))
    tr, va = meta_inputs(SeenRows(), "knn", X.iloc[:32], y, X.iloc[32:], inner)
    np.testing.assert_array_equal(tr, np.zeros((32, 1)))
    np.testing.assert_array_equal(va, np.zeros((8, 1)))


def test_log_changes_sizes_and_preserves_shape_ratios():
    X = pd.DataFrame({"Major_Axis_Length": [4, 10], "Area": [10, 20], "Extent": [0.7, 0.3]})
    log = transformed_sizes(X)
    np.testing.assert_allclose(log.Major_Axis_Length, np.log1p([4, 10]))
    np.testing.assert_array_equal(log.Extent, X.Extent)
    assert X.Area.tolist() == [10, 20]
