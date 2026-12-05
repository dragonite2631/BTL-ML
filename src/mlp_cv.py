"""Train and cache development-only MLP folds with an inner early-stopping split."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from src.data import approved_split_id, load_train, load_folds
from src.source import ROOT


GRID = list(product(((32, 16), (64, 32)), (0.0, 0.2)))
SEEDS = (42, 123, 2026)


def fit_es(X, y, hidden, dropout, seed, max_epochs=200):
    # X and y contain only the current outer training fold.
    opt, stop = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=42)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X[opt])
    x_train = torch.tensor(scaler.transform(X[opt]), dtype=torch.float32)
    x_es = torch.tensor(scaler.transform(X[stop]), dtype=torch.float32)
    y_train = torch.tensor(y[opt], dtype=torch.long)
    y_es = torch.tensor(y[stop], dtype=torch.long)
    layers = []
    width = X.shape[1]
    for next_width in hidden:
        layers.extend([nn.Linear(width, next_width), nn.ReLU(), nn.Dropout(dropout)])
        width = next_width
    layers.append(nn.Linear(width, len(np.unique(y))))
    model = nn.Sequential(*layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    shuffle = torch.Generator().manual_seed(seed)
    best_epoch, best_loss, history = 0, float("inf"), []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(opt), generator=shuffle).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(x_train[batch]), y_train[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            es_loss = loss_fn(model(x_es), y_es).item()
            train_loss = loss_fn(model(x_train), y_train).item()
        history.append((epoch, train_loss, es_loss))
        if es_loss < best_loss:
            best_epoch, best_loss = epoch, es_loss
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= 15:
            break
    model.load_state_dict(best_weights)
    return model.eval(), scaler, opt, stop, best_epoch, history


def _one_fold(X, y, ids, train, valid, hidden, dropout, seed, fold, ds, sid, folder):
    name = f"h{hidden[0]}_{hidden[1]}_d{dropout:g}"
    path = folder / f"{name}_s{seed}_f{fold}.zip"
    if path.is_file():
        try:
            with ZipFile(path) as archive:
                if archive.testzip() is None:
                    run = json.loads(archive.read("run.json"))
                    if (run["dataset"], run["split_id"], run["config"], run["seed"], run["fold"]) == (ds, sid, name, seed, fold):
                        return run
        except (BadZipFile, KeyError, ValueError):
            pass
    start = perf_counter()
    net, scaler, opt, stop, best, history = fit_es(X[train], y[train], hidden, dropout, seed)
    fit_time = perf_counter() - start
    start = perf_counter()
    with torch.no_grad():
        proba = net(torch.tensor(scaler.transform(X[valid]), dtype=torch.float32)).softmax(dim=1).numpy()
    predict_time = perf_counter() - start
    prediction = proba.argmax(axis=1)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    run = dict(dataset=ds, split_id=sid, model="mlp", config=name, hidden=list(hidden), dropout=dropout,
               seed=seed, fold=fold, n_available=len(train), n_optimization=len(opt), n_early_stop=len(stop),
               n_validation=len(valid), best_epoch=best, epochs=len(history), fit_seconds=fit_time,
               predict_seconds=predict_time, device="cpu", torch_version=str(torch.__version__),
               macro_f1=f1_score(y[valid], prediction, average="macro", labels=np.arange(proba.shape[1])),
               accuracy=accuracy_score(y[valid], prediction))
    oof = pd.DataFrame(dict(row_id=ids[valid], y_true=y[valid], y_pred=prediction))
    for c in range(proba.shape[1]):
        oof[f"proba_{c}"] = proba[:, c]
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("run.json", json.dumps(run))
        archive.writestr("early_stop_ids.json", json.dumps(ids[train[stop]].tolist()))
        archive.writestr("oof.csv", oof.to_csv(index=False))
        archive.writestr("history.csv", pd.DataFrame(history, columns=["epoch","train_loss","early_stop_loss"]).to_csv(index=False))
    tmp.replace(path)
    return run


def run_dataset(ds, root=ROOT, jobs=3):
    sid = approved_split_id(ds, root)
    frame, y, ids, labels = load_train(ds, root)
    if sorted(map(int, labels)) != list(range(len(labels))):
        raise ValueError("MLP yêu cầu mã lớp liên tiếp từ 0.")
    X = frame.to_numpy(dtype=np.float64)
    folds = load_folds(ds, root)
    fingerprint = sha256(Path(__file__).read_bytes() + (root / "requirements.txt").read_bytes()).hexdigest()[:16]
    folder = root / "reports/logs/mlp" / ds / sid / fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    def evaluate(pool, configs, seeds):
        return pool(delayed(_one_fold)(X, y, ids, tr, va, h, d, seed, fold, ds, sid, folder)
                    for h, d in configs for seed in seeds for fold, (tr, va) in enumerate(folds))
    with Parallel(n_jobs=jobs, backend="loky", inner_max_num_threads=1) as pool:
        grid_rows = evaluate(pool, GRID, [SEEDS[0]])
        grid = pd.DataFrame(grid_rows).groupby("config", sort=False).macro_f1.mean()
        chosen = grid.idxmax()
        params = next(r for r in grid_rows if r["config"] == chosen)
        other_rows = evaluate(pool, [(tuple(params["hidden"]), params["dropout"])], SEEDS[1:])
    return pd.DataFrame(grid_rows + other_rows), chosen, folder
