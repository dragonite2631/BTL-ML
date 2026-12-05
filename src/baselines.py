"""E1 development CV on the approved folds, with resumable per-config results."""

import hashlib
import json
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import platform
from time import perf_counter
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits
import yaml

from src.data import approved_split_id, load_train, load_folds
from src.pipelines import make_pipeline
from src.source import ROOT
from src.splits import save

LINEAR = ("dummy", "lr", "gnb", "knn")
TREE_SVM = ("dt", "rf", "svm", "xgb")
SCHEMA = ["dataset", "experiment", "model", "config_id", "split_id", "fold", "seed",
          "n_available", "n_optimization", "n_early_stop", "metric", "value", "preprocess_time",
          "fit_time", "predict_time", "epochs", "hardware", "package_version"]


def _csv(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def evaluate(name, params, X, y, ids, codes, folds, context):
    rows, predictions = [], []
    for fold, (tr, va) in enumerate(folds):
        model = make_pipeline(name, params, len(codes))
        X_train, X_valid = X.iloc[tr], X.iloc[va]
        start = perf_counter()
        model.fit(X_train, y[tr])
        total_fit = perf_counter() - start
        preprocess = getattr(model.named_steps["scale"], "fit_transform_seconds_", 0.)
        start = perf_counter()
        predicted = model.predict(X_valid)
        predict_time = perf_counter() - start
        prediction = pd.DataFrame(dict(row_id=ids[va], fold=fold, y_true=y[va], y_pred=predicted))
        np.testing.assert_array_equal(model.classes_, codes)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_valid)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
            for i in codes:
                prediction[f"proba_{i}"] = probabilities[:, i]
        predictions.append(prediction)
        for metric, value in (("macro_f1", f1_score(y[va], predicted, average="macro", labels=codes)),
                              ("accuracy", accuracy_score(y[va], predicted))):
            rows.append(dict(**context, fold=fold, metric=metric, value=value, n_available=len(tr),
                             preprocess_time=preprocess, fit_time=total_fit-preprocess, predict_time=predict_time))
    return pd.DataFrame(rows).reindex(columns=SCHEMA), pd.concat(predictions).sort_values("row_id")


def _pack(results, oof, params):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=2) as bundle:
        bundle.writestr("metrics.csv", _csv(results))
        bundle.writestr("oof.csv", _csv(oof))
        bundle.writestr("params.json", json.dumps(params, sort_keys=True))
    return buffer.getvalue()


def _unpack(path):
    with ZipFile(path) as bundle:
        scores = pd.read_csv(BytesIO(bundle.read("metrics.csv")), dtype={"config_id": str})
        oof = pd.read_csv(BytesIO(bundle.read("oof.csv")))
        return scores, oof


def run_group(ds, models, root=ROOT):
    split_id = approved_split_id(ds, root)
    X, y, ids, labels = load_train(ds, root)
    folds = load_folds(ds, root)
    expected = pd.DataFrame({"row_id": ids, "y_true": y})
    for fold, (_, valid) in enumerate(folds):
        expected.loc[valid, "fold"] = fold
    expected = expected.sort_values("row_id")
    codes = np.array(sorted(map(int, labels)))
    grids = yaml.safe_load((root / "configs/search_space.yaml").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("pipelines.py").read_bytes()
                                 + (root / "requirements.txt").read_bytes()).hexdigest()[:16]
    table_dir = root / "reports/tables/e1"
    runs, best = [], []
    for name in models:
        summaries, model_scores = [], []
        best_mean = -1.
        for params in ParameterGrid(grids[name]):
            cid = hashlib.sha256(json.dumps([name, params], sort_keys=True).encode()).hexdigest()[:16]
            cache = root / "reports/logs/e1" / split_id / fingerprint / name / f"{cid}.zip"
            pkg = version("xgboost") if name == "xgb" else version("scikit-learn")
            context = dict(dataset=ds, experiment="E1", model=name, config_id=cid, split_id=split_id,
                           seed=42, hardware=f"CPU {platform.machine()} (4 threads)", package_version=pkg)
            cached = False
            if cache.exists():
                try:
                    scores, oof = _unpack(cache)
                    cached = True
                except (BadZipFile, KeyError, pd.errors.ParserError):
                    pass
            if not cached:
                with threadpool_limits(limits=4):
                    scores, oof = evaluate(name, params, X, y, ids, codes, folds, context)
                save(cache, _pack(scores, oof, params))
            np.testing.assert_array_equal(oof[["row_id", "y_true", "fold"]], expected[["row_id", "y_true", "fold"]])
            assert len(scores) == 10 and scores["value"].between(0, 1).all()
            by_fold = scores.pivot(index="fold", columns="metric", values="value")
            assert by_fold.index.tolist() == list(range(5)) and by_fold.notna().all().all()
            summary = dict(**context, params=json.dumps(params, sort_keys=True), n_folds=5,
                           macro_f1=by_fold.macro_f1.mean(), sd_fold=by_fold.macro_f1.std(),
                           accuracy=by_fold.accuracy.mean())
            summaries.append(summary)
            model_scores.append(scores)
            if summary["macro_f1"] > best_mean:
                best_mean = summary["macro_f1"]
                selected, selected_oof = summary, oof
        best.append(dict(**selected, n_configs=len(summaries), n_fits=5*len(summaries)))
        runs.extend(summaries)
        save(table_dir / f"{ds}_{name}_folds.csv", _csv(pd.concat(model_scores)))
        save(root / "reports/predictions/e1" / f"{ds}_{name}_oof.csv", _csv(selected_oof))
    group = "linear" if tuple(models) == LINEAR else "tree_svm"
    save(table_dir / f"{ds}_{group}_grid.csv", _csv(pd.DataFrame(runs)))
    best = pd.DataFrame(best)
    save(table_dir / f"{ds}_{group}_best.csv", _csv(best))
    return best
