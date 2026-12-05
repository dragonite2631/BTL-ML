import numpy as np
from sklearn.model_selection import train_test_split
import torch

from src.mlp_cv import fit_es


def test_mlp_uses_only_optimization_rows_and_restores_best_epoch():
    rng = np.random.default_rng(24)
    y = np.tile([0, 1], 100)
    X = rng.normal(0, .2, (200, 2)) + (2 * y[:, None] - 1)
    expected, early = train_test_split(np.arange(len(y)), test_size=.15, stratify=y, random_state=42)
    X[early, 0] += 2
    model, scaler, opt, stop, best, history = fit_es(X, y, (32, 16), .2, 42, max_epochs=22)
    np.testing.assert_array_equal(opt, expected)
    np.testing.assert_array_equal(stop, early)
    np.testing.assert_allclose(scaler.mean_, X[expected].mean(axis=0))
    assert set(opt).isdisjoint(stop) and not model.training
    assert isinstance(model[-1], torch.nn.Linear)
    assert history[-1][1] < history[0][1]
    with torch.no_grad():
        x_es = torch.tensor(scaler.transform(X[stop]), dtype=torch.float32)
        loss = torch.nn.functional.cross_entropy(model(x_es), torch.tensor(y[stop], dtype=torch.long))
    np.testing.assert_allclose(loss.item(), min(h[2] for h in history), atol=1e-7)
    assert best == min(history, key=lambda h: h[2])[0]
    _, _, _, _, repeated_best, repeated = fit_es(X, y, (32, 16), .2, 42, max_epochs=22)
    assert repeated_best == best
    np.testing.assert_allclose(repeated, history, atol=1e-7)
