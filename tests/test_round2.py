import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from src.data import load_test
from src.improve import SoftVote, ThresholdClassifier
from src.interpret import integrated_gradients, neighbor_agreement


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).eval()
    x = np.random.default_rng(0).normal(size=(20, 5))
    direction = np.eye(3)[np.arange(20) % 3]
    _, gap = integrated_gradients(net, x, direction, steps=256)
    assert np.abs(gap).max() < 1e-2


def test_round2_flag_is_separate_from_round1(tmp_path, monkeypatch):
    monkeypatch.setenv("FINAL_EVAL", "1")
    monkeypatch.delenv("FINAL_EVAL_R2", raising=False)
    with pytest.raises(PermissionError):
        load_test("rice", tmp_path, flag="FINAL_EVAL_R2")


def test_threshold_stays_inside_score_range_and_predicts_binary():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=300) > 0.3).astype(int)
    model = ThresholdClassifier(LogisticRegression(), "predict_proba").fit(X, y)
    assert 0 < model.threshold_ < 1
    assert set(np.unique(model.predict(X))) <= {0, 1}
    assert model.inner_f1_tuned_ >= model.inner_f1_default_


def test_soft_vote_averages_members():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    vote = SoftVote([("a", LogisticRegression()), ("b", [LogisticRegression(C=0.1), LogisticRegression(C=10)])]).fit(X, y)
    parts = vote.member_proba(X)
    np.testing.assert_allclose(vote.predict_proba(X), (parts["a"] + parts["b"]) / 2)


def test_neighbor_agreement_excludes_self():
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    y = np.array([0, 0, 1, 1])
    np.testing.assert_allclose(neighbor_agreement(X, y, k=1), 1.0)
