"""Round 2: evaluate the pre-registered improvements on the round-1 folds, then score test once.

Order of operations, each guarded in code:
1. run_cv       - candidates on the same five train folds as round 1 (test untouched)
2. fit_validate - refit on all train rows, score the fixed validation set
3. lock         - apply the rule from configs/round2_plan.json, write the selection with model hashes
4. round2_test  - first call needs FINAL_EVAL_R2=1; later calls replay the saved predictions
"""

from io import BytesIO
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.data import approved_split_id, load_folds, load_test, load_train, load_val
from src.interpret import labels_of, mlp_oof_proba, neighbor_agreement
from src.pipelines import make_pipeline
from src.source import DATASETS, ROOT
from src.splits import save, sha256, verified_bytes
from src.stacking_dev import BASE, transformed_sizes

SEED = 42


def csv(path, frame):
    save(path, frame.to_csv(index=False, lineterminator="\n").encode())


def plan(root=ROOT):
    return json.loads((root / "configs/round2_plan.json").read_text(encoding="utf-8"))


def params(ds, root=ROOT):
    cfg = json.loads((root / "configs/g3_baselines.json").read_text(encoding="utf-8"))["datasets"][ds]
    if cfg["split_id"] != approved_split_id(ds, root):
        raise ValueError(f"{ds}: cấu hình G3 thuộc bộ chia khác.")
    return cfg["models"]


def build(ds, name, root=ROOT, probability=False):
    """Recreate a round-1 pipeline by name; probability=True adds Platt scaling to SVC."""
    p, n = params(ds, root), len(labels_of(ds, root))
    if name.startswith("stack_C"):
        bases = [(b, make_pipeline(b, p[b], n)) for b in BASE]
        meta = make_pipeline("lr", {"C": float(name.split("_C")[1])}, n)
        return StackingClassifier(estimators=bases, final_estimator=meta,
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1)
    base = name.removeprefix("log_")
    model = make_pipeline(base, p[base], n)
    if name.startswith("log_"):
        model.steps.insert(0, ("log_size", FunctionTransformer(transformed_sizes, validate=False)))
    if probability and base == "svm":
        # Platt scaling learnt on 5 internal folds, the replacement for SVC(probability=True).
        model = CalibratedClassifierCV(model, method="sigmoid", cv=5, ensemble=False)
    return model


# ---------------------------------------------------------------- candidate estimators

class ThresholdClassifier:
    """Binary classifier whose cut-off on the score is chosen by inner CV on its own training rows."""

    def __init__(self, base, method, inner=3, seed=SEED):
        self.base, self.method, self.inner, self.seed = base, method, inner, seed
        self.default = 0.5 if method == "predict_proba" else 0.0

    def score(self, X):
        s = getattr(self.model_, self.method)(X)
        return s[:, 1] if s.ndim == 2 else s

    def fit(self, X, y):
        cv = StratifiedKFold(self.inner, shuffle=True, random_state=self.seed)
        s = cross_val_predict(clone(self.base), X, y, cv=cv, method=self.method)
        s = s[:, 1] if s.ndim == 2 else s
        grid = np.unique(np.r_[np.quantile(s, np.linspace(.01, .99, 99)), self.default])
        scores = np.array([f1_score(y, (s > t).astype(int), average="macro") for t in grid])
        best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
        # Among equally good cut-offs keep the one closest to the default rule.
        self.threshold_ = grid[best[np.argmin(np.abs(grid[best] - self.default))]]
        self.inner_f1_default_ = f1_score(y, (s > self.default).astype(int), average="macro")
        self.inner_f1_tuned_ = scores.max()
        self.model_ = clone(self.base).fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict_default(self, X):
        return (self.score(X) > self.default).astype(int)

    def predict(self, X):
        return (self.score(X) > self.threshold_).astype(int)


class SeedMLP:
    """The round-1 MLP refit with a chosen seed for a fixed number of epochs; exposes probabilities."""

    def __init__(self, config, epochs, seed):
        self.config, self.epochs, self.seed = config, epochs, seed

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        h1, h2, dropout = re.fullmatch(r"h(\d+)_(\d+)_d([\d.]+)", self.config).groups()
        self.scaler = StandardScaler().fit(X)
        xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y), dtype=torch.long)
        self.net = nn.Sequential(nn.Linear(X.shape[1], int(h1)), nn.ReLU(), nn.Dropout(float(dropout)),
                                 nn.Linear(int(h1), int(h2)), nn.ReLU(), nn.Dropout(float(dropout)),
                                 nn.Linear(int(h2), len(np.unique(y))))
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0.0001)
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(yt), generator=gen).split(64):
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(self.net(xt[batch]), yt[batch]).backward()
                opt.step()
        self.net.eval()
        return self

    def predict_proba(self, X):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor(self.scaler.transform(X), dtype=torch.float32)).softmax(1).numpy()


class SoftVote:
    """Equal-weight average of member probabilities. Members may themselves be lists (seed ensembles)."""

    def __init__(self, members):
        self.members = members

    @staticmethod
    def _proba(member, X):
        if isinstance(member, list):
            return np.mean([m.predict_proba(X) for m in member], axis=0)
        return member.predict_proba(X)

    def fit(self, X, y):
        for _, member in self.members:
            for m in member if isinstance(member, list) else [member]:
                m.fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def member_proba(self, X):
        return {name: self._proba(member, X) for name, member in self.members}

    def predict_proba(self, X):
        return np.mean(list(self.member_proba(X).values()), axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def soft_vote(ds, root=ROOT):
    svm = plan(root)["members"][ds]["svm"]
    epochs = json.loads((root / "configs/mlp_epochs.json").read_text(encoding="utf-8"))[ds]
    seeds = plan(root)["fixed"]["mlp_seeds"]
    return SoftVote([("svm", build(ds, svm, root, probability=True)), ("xgb", build(ds, "xgb", root)),
                     ("mlp", [SeedMLP(epochs["config"], epochs["epochs"], s) for s in seeds])])


def candidates(ds, root=ROOT):
    """Pre-registered round-2 candidates for one dataset."""
    out = {}
    base = plan(root)["members"][ds].get("threshold_base")
    if base:
        method = "predict_proba" if base.startswith("stack_") else "decision_function"
        out[f"{base}_thr"] = lambda: ThresholdClassifier(build(ds, base, root), method)
    out["soft_vote"] = lambda: soft_vote(ds, root)
    return out


# ---------------------------------------------------------------- 1. CV on round-1 folds

def champion(ds, root=ROOT):
    chosen = pd.read_csv(root / "reports/tables/error_dev/selected_models.csv").set_index("dataset").loc[ds]
    folds = pd.read_csv(root / f"reports/tables/error_dev/{ds}_per_fold.csv").set_index("fold")[chosen.winner]
    return chosen.winner, folds


def run_cv(ds, root=ROOT):
    X, y, ids, labels = load_train(ds, root)
    folds = load_folds(ds, root)
    mlp = mlp_oof_proba(ds, root)
    codes = list(range(len(labels)))
    rows, oof = [], []

    def record(fold, name, va, pred, role):
        rows.append(dict(fold=fold, candidate=name, role=role, macro_f1=f1_score(y[va], pred, labels=codes, average="macro"),
                         accuracy=accuracy_score(y[va], pred)))
        oof.append(pd.DataFrame(dict(fold=fold, candidate=name, row_id=ids[va], y_true=y[va], y_pred=pred)))

    for fold, (tr, va) in enumerate(folds):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        with threadpool_limits(limits=4):
            for name, make in candidates(ds, root).items():
                if name == "soft_vote":
                    vote = make()
                    svm, xgb = vote.members[0][1], vote.members[1][1]
                    p_svm = svm.fit(Xtr, y[tr]).predict_proba(Xva)
                    p_xgb = xgb.fit(Xtr, y[tr]).predict_proba(Xva)
                    # MLP probabilities come from the round-1 runs on these folds (early stopping inside the fold).
                    p_mlp = np.mean([p.loc[ids[va]].to_numpy() for p in mlp.values()], axis=0)
                    for member, p in (("svm_proba", p_svm), ("xgb", p_xgb), ("mlp_3seeds", p_mlp)):
                        record(fold, member, va, p.argmax(1), "thành viên")
                    record(fold, name, va, ((p_svm + p_xgb + p_mlp) / 3).argmax(1), "ứng viên")
                else:
                    model = make().fit(Xtr, y[tr])
                    record(fold, name.removesuffix("_thr") + "_t_default", va, model.predict_default(Xva), "tham chiếu")
                    record(fold, name, va, model.predict(Xva), "ứng viên")
                    rows[-1]["threshold"] = model.threshold_
    folds_table = pd.DataFrame(rows)
    winner, champ = champion(ds, root)
    folds_table["champion_f1"] = folds_table.fold.map(champ)
    folds_table["delta"] = folds_table.macro_f1 - folds_table.champion_f1
    summary = folds_table.groupby(["candidate", "role"], sort=False).agg(
        macro_f1=("macro_f1", "mean"), sd_fold=("macro_f1", "std"), delta=("delta", "mean"),
        wins=("delta", lambda d: int((d > 1e-12).sum())), accuracy=("accuracy", "mean")).reset_index()
    summary.insert(0, "champion", winner)
    summary.insert(0, "dataset", ds)
    csv(root / f"reports/tables/round2/{ds}_cv_folds.csv", folds_table.assign(dataset=ds))
    csv(root / f"reports/tables/round2/{ds}_cv_summary.csv", summary)
    csv(root / f"reports/predictions/round2/{ds}_oof.csv", pd.concat(oof, ignore_index=True))
    return summary, folds_table


# ---------------------------------------------------------------- 2. refit and validate

def fit_validate(ds, root=ROOT):
    X, y, _, labels = load_train(ds, root)
    Xv, yv, _, _ = load_val(ds, root)
    codes = list(range(len(labels)))
    sid = approved_split_id(ds, root)
    rows = []
    for name, make in candidates(ds, root).items():
        with threadpool_limits(limits=4):
            model = make().fit(X, y)
        blob = BytesIO()
        joblib.dump(model, blob, compress=3)
        path = f"models/round2_{ds}_{name}.pkl"
        save(root / path, blob.getvalue())
        pred = model.predict(Xv)
        rows.append(dict(dataset=ds, candidate=name, split_id=sid, val_macro_f1=f1_score(yv, pred, labels=codes, average="macro"),
                         val_accuracy=accuracy_score(yv, pred), model_file=path, model_sha256=sha256(blob.getvalue()),
                         threshold=getattr(model, "threshold_", np.nan)))
    table = pd.DataFrame(rows)
    csv(root / f"reports/tables/round2/{ds}_validation.csv", table)
    return table


# ---------------------------------------------------------------- 3. lock the challenger

def lock(root=ROOT):
    rule = plan(root)["selection"]["replace_champion_if"]
    receipt = root / "reports/metadata/round2_test_run.json"
    evaluation = pd.read_csv(root / "reports/evaluation_results.csv")
    rows = []
    for ds in DATASETS:
        cv = pd.read_csv(root / f"reports/tables/round2/{ds}_cv_summary.csv")
        cv = cv[cv.role.eq("ứng viên")].set_index("candidate")
        val = pd.read_csv(root / f"reports/tables/round2/{ds}_validation.csv").set_index("candidate")
        best = cv.macro_f1.idxmax()
        champ = cv.champion.iloc[0]
        champ_val = evaluation.query("dataset == @ds and model == @champ").val_macro_f1.item()
        manifest = json.loads((root / f"reports/metadata/splits/{ds}_split.json").read_text(encoding="utf-8"))
        delta_val = val.at[best, "val_macro_f1"] - champ_val
        replace = bool(cv.at[best, "delta"] > rule["cv5_delta_greater_than"] and cv.at[best, "wins"] >= rule["min_fold_wins"]
                       and delta_val >= rule["val_delta_at_least"])
        rows.append(dict(dataset=ds, champion=champ, challenger=best, cv_challenger=cv.at[best, "macro_f1"],
                         cv_delta=cv.at[best, "delta"], fold_wins=int(cv.at[best, "wins"]), val_champion=champ_val,
                         val_challenger=val.at[best, "val_macro_f1"], val_delta=delta_val, replace_champion=replace,
                         split_id=val.at[best, "split_id"], model_file=val.at[best, "model_file"],
                         model_sha256=val.at[best, "model_sha256"], test_sha256=manifest["test_sha256"]))
    table = pd.DataFrame(rows)
    path = root / "configs/round2_selection.csv"
    blob = table.to_csv(index=False, lineterminator="\n").encode()
    if receipt.exists():
        # After test has been opened the selection must not move.
        if sha256(path.read_bytes()) != json.loads(receipt.read_text(encoding="utf-8"))["selection_sha256"]:
            raise ValueError("Danh sách vòng 2 đã khác bản dùng khi chấm test.")
        return pd.read_csv(path)
    save(path, blob)
    return table


# ---------------------------------------------------------------- 4. test once, then replay

def round2_test(root=ROOT):
    from src.final_evaluation import final_predictions

    path = root / "configs/round2_selection.csv"
    selection_blob = path.read_bytes()
    selection = pd.read_csv(BytesIO(selection_blob)).set_index("dataset")
    receipt_path = root / "reports/metadata/round2_test_run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if receipt is not None and receipt["selection_sha256"] != sha256(selection_blob):
        raise ValueError("Danh sách vòng 2 đã thay đổi sau khi chấm test.")
    if receipt is None and os.environ.get("FINAL_EVAL_R2") != "1":
        raise PermissionError("Lần chấm test vòng 2 đầu tiên cần FINAL_EVAL_R2=1.")
    _, round1 = final_predictions(root)
    frames, digests = {}, {}
    for ds, row in selection.iterrows():
        manifest = json.loads((root / f"reports/metadata/splits/{ds}_split.json").read_text(encoding="utf-8"))
        if approved_split_id(ds, root) != row.split_id or manifest["test_sha256"] != row.test_sha256:
            raise ValueError(f"{ds}: bộ chia hoặc test khác bản đã khóa.")
        out = root / f"reports/predictions/test_round2/{ds}.csv"
        if receipt is None:
            model = joblib.load(BytesIO(verified_bytes(root / row.model_file, row.model_sha256)))
            X, y, ids, labels = load_test(ds, root, flag="FINAL_EVAL_R2")
            Xtr, ytr, _, _ = load_train(ds, root)
            pred = model.predict(X)
            champ = round1[ds].set_index("row_id").loc[ids]
            frame = pd.DataFrame({"row_id": ids, "true_label": [labels[str(i)] for i in y],
                                  "champion_label": champ.pred_label.to_numpy(),
                                  "challenger_label": [labels[str(i)] for i in pred],
                                  "neighbor_agreement": neighbor_agreement(Xtr, ytr, X, y)})
            assert (frame.true_label.to_numpy() == champ.true_label.to_numpy()).all()
            blob = frame.to_csv(index=False, lineterminator="\n").encode()
            save(out, blob)
            digests[ds] = sha256(blob)
        else:
            blob = verified_bytes(out, receipt["prediction_sha256"][ds])
        frames[ds] = pd.read_csv(BytesIO(blob))
        if frames[ds].row_id.tolist() != manifest["test_row_ids"]:
            raise ValueError(f"{ds}: ID dự đoán vòng 2 khác danh sách test.")
    if receipt is None:
        save(receipt_path, (json.dumps({"selection_sha256": sha256(selection_blob), "prediction_sha256": digests},
                                       indent=2) + "\n").encode())
    return selection, frames


def compare_on_test(ds, frame, root=ROOT, n_boot=5000, seed=SEED):
    """Champion versus challenger on identical test rows: McNemar, paired bootstrap and per-class recall."""
    names = labels_of(ds, root)
    y = frame.true_label.to_numpy()
    a, b = frame.champion_label.to_numpy(), frame.challenger_label.to_numpy()
    f1 = lambda t, p: f1_score(t, p, labels=names, average="macro")
    only_a, only_b = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    p_value = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        deltas.append(f1(y[i], b[i]) - f1(y[i], a[i]))
    lo, hi = np.quantile(deltas, [.025, .975])
    summary = dict(dataset=ds, test_rows=len(y), champion_f1=f1(y, a), challenger_f1=f1(y, b), delta=f1(y, b) - f1(y, a),
                   ci95_low=lo, ci95_high=hi, champion_errors=int((a != y).sum()), challenger_errors=int((b != y).sum()),
                   fixed_by_challenger=only_b, new_errors=only_a, mcnemar_p=p_value)
    _, rec_a, _, sup = precision_recall_fscore_support(y, a, labels=names, zero_division=0)
    _, rec_b, _, _ = precision_recall_fscore_support(y, b, labels=names, zero_division=0)
    classes = pd.DataFrame(dict(label=names, support=sup, recall_champion=rec_a, recall_challenger=rec_b,
                                change=rec_b - rec_a))
    hard = frame.assign(champion_wrong=a != y, challenger_wrong=b != y)
    hardness = pd.DataFrame([dict(group=g, n=int(m.sum()), median_agreement=float(hard.neighbor_agreement[m].median()),
                                  share_minority=float((hard.neighbor_agreement[m] < .5).mean()))
                             for g, m in (("Cả hai đúng", ~hard.champion_wrong & ~hard.challenger_wrong),
                                          ("Chỉ champion sai", hard.champion_wrong & ~hard.challenger_wrong),
                                          ("Chỉ challenger sai", ~hard.champion_wrong & hard.challenger_wrong),
                                          ("Cả hai sai", hard.champion_wrong & hard.challenger_wrong)) if m.any()])
    folder = root / "reports/tables/round2"
    csv(folder / f"{ds}_test_classes.csv", classes)
    csv(folder / f"{ds}_test_hardness.csv", hardness)
    return summary, classes, hardness
