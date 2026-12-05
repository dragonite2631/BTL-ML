import numpy as np

from src.pipelines import make_pipeline


def test_probabilities_follow_encoded_classes():
    x = np.array([[8.], [8.1], [0.], [0.1], [4.], [4.1]])
    y = np.array([2, 2, 0, 0, 1, 1])
    model = make_pipeline("gnb", {}, n_classes=3).fit(x, y)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    np.testing.assert_array_equal(model.predict_proba(x).argmax(axis=1), y)
