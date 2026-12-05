"""Select models by CV on train, refit them on train, then score fixed validation."""

from io import BytesIO
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.baselines import LINEAR, TREE_SVM, run_group
from src.data import approved_split_id, load_train, load_val
from src.dev_errors import compare_errors, draw_confusion
from src.mlp_cv import run_dataset
from src.mlp_report import evaluate_results
from src.pipelines import make_pipeline
from src.source import DATASETS, ROOT
from src.splits import save, sha256, verified_bytes
from src.stacking_dev import BASE, run_candidates, transformed_sizes


def csv_file(path, frame):
    save(path, frame.to_csv(index=False, lineterminator="\n").encode())


def lock_baselines(summary, root=ROOT):
    path = root / "reports/tables/e1/g3_model_summary.csv"
    settings = dict(selection="mean_fold_macro_f1",
                    meta_C=[0.1, 1, 10], inner_folds=3, seed=42, datasets={})
    for ds in DATASETS:
        group = summary[summary.dataset.eq(ds)]
        sid = approved_split_id(ds, root)
        if not group.model.is_unique or set(group.model) != set(LINEAR + TREE_SVM) or set(group.split_id) != {sid}:
            raise ValueError(f"{ds}: kết quả cơ sở chưa đủ hoặc thuộc bộ chia khác.")
        settings["datasets"][ds] = dict(split_id=sid, models={r.model: json.loads(r.params) for r in group.itertuples()})
    csv_file(path, summary)
    settings["e1_sha256"] = sha256(path.read_bytes())
    save(root / "configs/g3_baselines.json", json.dumps(settings, indent=2).encode())
    return settings


def prepare_cv(root=ROOT):
    tables = root / "reports/tables"
    summaries = [run_group(ds, group, root) for ds in DATASETS for group in (LINEAR, TREE_SVM)]
    e1 = pd.concat(summaries, ignore_index=True)
    lock_baselines(e1, root)
    leaders = []
    for ds in DATASETS:
        run_candidates(ds, root)
        detail, _, _ = compare_errors(ds, root)
        leaders.append(detail["summary"])
    csv_file(tables / "error_dev/selected_models.csv", pd.concat(leaders,ignore_index=True))
    mlp_rows, epochs = [], {}
    for ds in DATASETS:
        runs, chosen, folder = run_dataset(ds, root, jobs=1)
        info, _, _, _, _ = evaluate_results(ds, runs, chosen, folder, root)
        mlp_rows.append(info)
        epochs[ds] = dict(config=chosen, split_id=info["split_id"], epochs=info["refit_epochs"])
    csv_file(tables / "mlp/model_comparison.csv",pd.DataFrame(mlp_rows))
    save(root / "configs/mlp_epochs.json",json.dumps(epochs, indent=2).encode())


class FixedEpochMLP:
    """Refit the CV-selected architecture on every train row for the chosen epoch count."""

    def __init__(self, config, epochs):
        self.config, self.epochs = config, epochs

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(42)
        match = re.fullmatch(r"h(\d+)_(\d+)_d([\d.]+)", self.config)
        if match is None or self.epochs < 1:
            raise ValueError(f"Cấu hình MLP không hợp lệ: {self.config}, {self.epochs} epoch.")
        h1, h2, dropout = int(match[1]), int(match[2]), float(match[3])
        self.scaler = StandardScaler().fit(X)
        xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        self.net = nn.Sequential(
            nn.Linear(X.shape[1], h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, len(np.unique(y))),
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0.0001)
        shuffle = torch.Generator().manual_seed(42)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(y), generator=shuffle).split(64):
                optimizer.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(self.net(xt[batch]), yt[batch]).backward()
                optimizer.step()
        self.net.eval()
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            features = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
            return self.net(features).argmax(1).numpy()


def fit_train_models(root=ROOT):
    cfg = json.loads((root / "configs/g3_baselines.json").read_text())
    epochs = json.loads((root / "configs/mlp_epochs.json").read_text())
    tables = root / "reports/tables"
    rows = []
    for ds in DATASETS:
        X, y, ids, labels = load_train(ds, root)
        sid = approved_split_id(ds, root)
        if sid != cfg["datasets"][ds]["split_id"] or sid != epochs[ds]["split_id"]:
            raise ValueError(f"{ds}: cấu hình huấn luyện khác bộ chia hiện tại.")
        params = cfg["datasets"][ds]["models"]
        model_count = len(labels)
        e1 = pd.read_csv(tables / "e1/g3_model_summary.csv").query("dataset == @ds")
        assert set(e1.split_id) == {sid}
        scores = dict(zip(e1.model, e1.macro_f1))
        adv = pd.read_csv(tables / f"candidates/{ds}_ranking.csv")
        assert set(adv.split_id) == {sid}
        stack = adv[adv.candidate.str.startswith("stack_C")].sort_values("macro_f1", ascending=False, kind="stable").iloc[0]
        log_scores = adv[adv.candidate.isin(["log_lr", "log_svm"])].set_index("candidate")
        scores.update(log_scores.macro_f1.to_dict())
        scores[stack.candidate] = stack.macro_f1
        scores["mlp"] = pd.read_csv(tables / f"mlp/{ds}_seeds.csv").set_index("seed").at[42,"macro_f1"]
        winner = max(scores, key=scores.get)
        for name, cv_f1 in scores.items():
            if name == "mlp":
                model = FixedEpochMLP(epochs[ds]["config"],epochs[ds]["epochs"])
            elif name.startswith("stack_C"):
                bases = [(n,make_pipeline(n,params[n],model_count)) for n in BASE]
                meta = make_pipeline("lr",{"C":float(name.split("_C")[1])},model_count)
                model = StackingClassifier(estimators=bases, final_estimator=meta,
                    cv=StratifiedKFold(3,shuffle=True,random_state=42),n_jobs=1)
            else:
                base = name.removeprefix("log_")
                model = make_pipeline(base,params[base],model_count)
                if name.startswith("log_"):
                    model.steps.insert(0,("log_size",FunctionTransformer(transformed_sizes,validate=False)))
            with threadpool_limits(limits=4):
                model.fit(X, y)
            out = BytesIO()
            joblib.dump(model,out,compress=3)
            blob = out.getvalue()
            filename=f"models/{ds}_{name}_train.pkl"
            save(root/filename,blob)
            rows.append(dict(dataset=ds, model=name,split_id=sid,train_rows=len(ids),train_cv_macro_f1=cv_f1,
                             selected_by_train_cv=name==winner,file=filename,sha256=sha256(blob)))
    registry = pd.DataFrame(rows)
    csv_file(root / "models/index.csv", registry)
    return registry


def score_validation(root=ROOT):
    registry = pd.read_csv(root / "models/index.csv")
    rows = []
    for ds in DATASETS:
        X, y, ids, labels = load_val(ds, root)
        group = registry[registry.dataset.eq(ds)]
        if len(group) != 12 or not group.model.is_unique or group.selected_by_train_cv.sum() != 1:
            raise ValueError(f"{ds}: danh mục mô hình thiếu, trùng hoặc chưa xác định được mô hình dẫn đầu.")
        if set(group.split_id) != {approved_split_id(ds, root)}:
            raise ValueError(f"{ds}: mô hình và tập validation thuộc hai cách chia khác nhau.")
        codes = sorted(map(int,labels))
        names = [labels[str(c)] for c in codes]
        predictions = pd.DataFrame(dict(row_id=ids,y_true=y))
        for r in group.itertuples():
            estimator = joblib.load(BytesIO(verified_bytes(root / r.file, r.sha256)))
            pred = estimator.predict(X)
            predictions[r.model] = pred
            rows.append(dict(dataset=ds, model=r.model,split_id=r.split_id,train_rows=r.train_rows,
                val_rows=len(ids),train_cv_macro_f1=r.train_cv_macro_f1,val_macro_f1=f1_score(y, pred,labels=codes,average="macro"),
                val_accuracy=accuracy_score(y, pred),selected_by_train_cv=r.selected_by_train_cv))
            if r.selected_by_train_cv:
                counts = confusion_matrix(y, pred,labels=codes)
                prec,rec,f1,support = precision_recall_fscore_support(y, pred,labels=codes,zero_division=0)
                csv_file(root / f"reports/tables/validation/{ds}_classes.csv",
                         pd.DataFrame(dict(label=names,support=support,precision=prec,recall=rec,f1=f1)))
                csv_file(root / f"reports/tables/validation/{ds}_confusion.csv",
                         pd.DataFrame(counts,index=names,columns=names).rename_axis("true_label").reset_index())
                draw_confusion(counts,names,ds,r.model,root / f"reports/figures/validation/{ds}_confusion.png",
                               scope="val cố định")
        csv_file(root / f"reports/predictions/validation/{ds}.csv",predictions)
    result = pd.DataFrame(rows)
    csv_file(root / "reports/evaluation_results.csv",result)
    return result
