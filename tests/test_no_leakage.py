import numpy as np

from src.pipelines import make_pipeline


def test_scaler_uses_fold_train_only():
    train = np.array([[0.], [2.], [4.], [6.]])
    model = make_pipeline("lr", {"C": 1}, n_classes=2).fit(train, [0, 0, 1, 1])
    model.predict([[50000.]])
    np.testing.assert_allclose(model.named_steps["scale"].mean_, [3.])
