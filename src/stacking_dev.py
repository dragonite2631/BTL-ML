"""Evaluate stacking and two prespecified size transforms on the approved dev folds."""

import json
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from src.data import approved_split_id, load_train, load_folds
from src.pipelines import make_pipeline
from src.source import ROOT
from src.splits import save, verified_bytes


BASE = ("knn", "svm", "rf")
SIZE_COLUMNS = {"Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "ConvexArea", "EquivDiameter"}


def locked_settings(dataset, root):
    settings = json.loads((root / "configs/g3_baselines.json").read_text(encoding="utf-8"))
    verified_bytes(root / "reports/tables/e1/g3_model_summary.csv", settings["e1_sha256"])
    if approved_split_id(dataset, root) != settings["datasets"][dataset]["split_id"]:
        raise ValueError("Cấu hình G3 và bộ chia không khớp.")
    return settings


def meta_inputs(estimator, name, X, y, validation, inner):
    method = "decision_function" if name == "svm" else "predict_proba"
    train_scores = cross_val_predict(estimator, X, y, cv=inner, method=method)
    estimator.fit(X, y)
    valid_scores = getattr(estimator, method)(validation)
    if len(estimator.classes_) == 2:
        if method == "predict_proba":
            train_scores, valid_scores = train_scores[:, 1], valid_scores[:, 1]
        train_scores, valid_scores = train_scores[:, None], valid_scores[:, None]
    return train_scores, valid_scores


def transformed_sizes(X):
    result = X.copy()
    columns = [c for c in X if c.replace("_", "") in SIZE_COLUMNS]
    if not columns or result[columns].lt(0).any().any():
        raise ValueError("Các cột kích thước phải có giá trị không âm.")
    result[columns] = np.log1p(result[columns])
    return result


def score_prediction(fold, variant, ids, y, pred, seconds):
    scores = dict(fold=fold, candidate=variant, macro_f1=f1_score(y, pred, average="macro"),
                  accuracy=accuracy_score(y, pred), elapsed_s=seconds)
    predictions = pd.DataFrame(dict(fold=fold, candidate=variant, row_id=ids, y_true=y, y_pred=pred))
    return scores, predictions


def run_candidates(dataset, root=ROOT):
    settings = locked_settings(dataset, root)
    cfg = settings["datasets"][dataset]
    X, y, ids, labels = load_train(dataset, root)
    log_X = transformed_sizes(X)
    folds = load_folds(dataset, root)
    n_classes = len(labels)
    rows, oof = [], []
    drops = ("none", *BASE) if dataset == "rice" else ("none",)
    for fold, (tr, va) in enumerate(folds):
        inner = list(StratifiedKFold(settings["inner_folds"], shuffle=True, random_state=settings["seed"])
                     .split(X.iloc[tr], y[tr]))
        parts = {}
        with threadpool_limits(limits=4):
            for name in BASE:
                start = perf_counter()
                estimator = make_pipeline(name, cfg["models"][name], n_classes)
                train_scores, valid_scores = meta_inputs(estimator, name, X.iloc[tr], y[tr], X.iloc[va], inner)
                parts[name] = (train_scores, valid_scores, perf_counter() - start)
            for drop, c in product(drops, settings["meta_C"]):
                kept = [p for name, p in parts.items() if name != drop]
                start = perf_counter()
                model = make_pipeline("lr", {"C": c}, n_classes)
                model.fit(np.hstack([p[0] for p in kept]), y[tr])
                pred = model.predict(np.hstack([p[1] for p in kept]))
                elapsed = perf_counter() - start + sum(p[2] for p in kept)
                variant = f"stack_C{c}" if drop == "none" else f"drop_{drop}_C{c}"
                scores, predictions = score_prediction(fold, variant, ids[va], y[va], pred, elapsed)
                rows.append(scores)
                oof.append(predictions)
            for name in ("lr", "svm"):
                start = perf_counter()
                model = make_pipeline(name, cfg["models"][name], n_classes)
                model.fit(log_X.iloc[tr], y[tr])
                pred = model.predict(log_X.iloc[va])
                scores, predictions = score_prediction(fold, f"log_{name}", ids[va], y[va], pred, perf_counter()-start)
                rows.append(scores)
                oof.append(predictions)
    scores = pd.DataFrame(rows)
    predictions = pd.concat(oof, ignore_index=True)
    ranking = scores.groupby("candidate", sort=False).agg(
        macro_f1=("macro_f1", "mean"), sd_fold=("macro_f1", "std"), accuracy=("accuracy", "mean"),
        seconds=("elapsed_s", "sum"), n_folds=("fold", "count")).reset_index()
    full_stack = ranking[ranking.candidate.str.startswith("stack_")]
    best_c = full_stack.loc[full_stack.macro_f1.idxmax(), "candidate"].split("_C")[1]
    keep = ranking.loc[~ranking.candidate.str.startswith("drop_") | ranking.candidate.str.endswith(f"_C{best_c}"), "candidate"]
    ranking = ranking[ranking.candidate.isin(keep)].copy()
    scores = scores[scores.candidate.isin(keep)].copy()
    predictions = predictions[predictions.candidate.isin(keep)].copy()
    for frame in (ranking, scores, predictions):
        frame.insert(0, "split_id", cfg["split_id"])
        frame.insert(0, "dataset", dataset)
    for name, frame in (("ranking", ranking), ("folds", scores), ("oof", predictions)):
        folder = "predictions" if name == "oof" else "tables"
        save(root / f"reports/{folder}/candidates/{dataset}_{name}.csv",
             frame.to_csv(index=False, lineterminator="\n").encode())
    return ranking
