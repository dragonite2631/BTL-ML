"""Single-fold development pilots. Timings and scores are recorded apart from E1."""

from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

from src.data import approved_split_id, load_train, load_folds
from src.source import ROOT


def _pilot_input(ds, root):
    split_id = approved_split_id(ds, root)
    X, y, ids, labels = load_train(ds, root)
    tr, va = load_folds(ds, root)[0]
    assert set(ids[tr]).isdisjoint(ids[va])
    return X, y, ids, labels, tr, va, split_id


def _save_result(result, root):
    folder = root / "reports" / "logs" / "pilot"
    folder.mkdir(parents=True, exist_ok=True)
    result["process_rss_mib"] = round(psutil.Process().memory_info().rss / 2**20, 1)
    path = folder / f"{result['model']}_{result['dataset']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def mlp_pilot(root=ROOT):
    X, y, ids, labels, tr, va, split_id = _pilot_input("raisin", root)
    opt, es = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42)
    assert set(ids[opt]).isdisjoint(ids[es]) and set(opt) | set(es) == set(tr)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    started = perf_counter()
    scaler = StandardScaler().fit(X.iloc[opt])
    Xt = torch.tensor(scaler.transform(X), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    preprocess = perf_counter() - started
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(),
                              torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, len(labels)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = torch.nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(42)
    best_loss, best_epoch = float("inf"), 0
    started = perf_counter()
    for epoch in range(1, 201):
        net.train()
        for batch in torch.as_tensor(opt)[torch.randperm(len(opt), generator=generator)].split(64):
            optimizer.zero_grad()
            loss_fn(net(Xt[batch]), yt[batch]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            es_loss = loss_fn(net(Xt[es]), yt[es]).item()
        if es_loss < best_loss:
            best_loss, best_epoch, best_weights = es_loss, epoch, deepcopy(net.state_dict())
        if epoch - best_epoch >= 15:
            break
    net.load_state_dict(best_weights)
    fit_time = perf_counter() - started
    started = perf_counter()
    with torch.no_grad():
        pred = net(Xt[va]).argmax(dim=1).numpy()
    return _save_result(dict(model="mlp", dataset="raisin", status="ok", split_id=split_id, fold=0, seed=42,
        device="cpu", package_version=version("torch"), n_available=len(tr), n_optimization=len(opt),
        n_early_stop=len(es), n_validation=len(va), hidden=[32,16], best_epoch=best_epoch, epochs=epoch,
        best_es_loss=best_loss, preprocess_time=preprocess, fit_time=fit_time, predict_time=perf_counter()-started,
        macro_f1=f1_score(y[va], pred, average="macro"), accuracy=accuracy_score(y[va], pred)), root)


def tabpfn_pilot(ds, root=ROOT):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model

    X, y, _, _, tr, va, split_id = _pilot_input(ds, root)
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    model = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, device="cpu", random_state=42)
    checkpoint = Path(model.model_path)
    result = dict(model="tabpfn", dataset=ds, fold=0, seed=42, split_id=split_id, device="cpu",
                  package_version=version("tabpfn"), model_version=ModelVersion.V3_5.value,
                  checkpoint=checkpoint.name, cache_hit=checkpoint.is_file(), n_available=len(tr), n_validation=len(va))
    started = perf_counter()
    if not result["cache_hit"]:
        outcome = download_model(checkpoint, version=ModelVersion.V3_5, which="classifier", model_name=checkpoint.name)
        if outcome != "ok":
            result.update(status="blocked", error="\n".join(f"{type(e).__name__}: {e}" for e in outcome),
                          checkpoint_time=perf_counter()-started)
            return _save_result(result, root)
    result["checkpoint_time"] = perf_counter()-started
    started = perf_counter()
    model.fit(X.iloc[tr], y[tr])
    result["fit_time"] = perf_counter()-started
    started = perf_counter()
    pred = model.predict(X.iloc[va])
    result.update(status="ok", predict_time=perf_counter()-started, accuracy=accuracy_score(y[va], pred),
                  macro_f1=f1_score(y[va], pred, average="macro"))
    return _save_result(result, root)
