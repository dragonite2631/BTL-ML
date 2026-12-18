"""Round-2 diagnostics: replay errors, measure sample hardness and explain models.

Everything here reads train out-of-fold predictions and the fixed validation set.
The test partition is never opened, so the hypotheses written after this step are
not informed by test errors.
"""

from io import BytesIO
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch
from xgboost import DMatrix

from src.data import approved_split_id, load_folds, load_train, load_val
from src.source import ROOT
from src.splits import save, verified_bytes

# Models whose predictions are replayed on the incumbent's mistakes.
REPLAY = ("lr", "knn", "rf", "svm", "xgb", "log_svm", "mlp")
EXPLAINED = ("winner", "svm", "xgb", "mlp")
COLORS = {"Đúng": "#9aa7b4", "Sai": "#c0392b"}


def csv(path, frame):
    save(path, frame.to_csv(index=False, lineterminator="\n").encode())


def labels_of(ds, root=ROOT):
    names = json.loads((root / f"reports/metadata/labels/{ds}_labels.json").read_text(encoding="utf-8"))
    return [names[str(c)] for c in sorted(map(int, names))]


def size_columns(ds, root=ROOT):
    return json.loads((root / "configs/feature_schema.json").read_text(encoding="utf-8"))[ds]["log1p"]


def registry(ds, root=ROOT):
    table = pd.read_csv(root / "models/index.csv")
    table = table[table.dataset.eq(ds)].set_index("model")
    if set(table.split_id) != {approved_split_id(ds, root)}:
        raise ValueError(f"{ds}: danh mục mô hình thuộc bộ chia khác.")
    return table


def winner_name(ds, root=ROOT):
    table = registry(ds, root)
    return table.index[table.selected_by_train_cv].item()


def load_model(ds, name, root=ROOT):
    row = registry(ds, root).loc[winner_name(ds, root) if name == "winner" else name]
    return joblib.load(BytesIO(verified_bytes(root / row.file, row.sha256)))


# ---------------------------------------------------------------- OOF replay

def oof_table(ds, root=ROOT):
    """One out-of-fold prediction per train row for every replayed model."""
    _, y, ids, _ = load_train(ds, root)
    sid = approved_split_id(ds, root)
    folds = load_folds(ds, root)
    fold_of = np.empty(len(ids), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k
    out = pd.DataFrame({"fold": fold_of, "y_true": y}, index=pd.Index(ids, name="row_id"))
    candidates = pd.read_csv(root / f"reports/predictions/candidates/{ds}_oof.csv")
    candidates = candidates[candidates.split_id.eq(sid)]
    mlp = pd.read_csv(root / f"reports/predictions/mlp/{ds}_oof.csv")
    mlp = mlp[mlp.split_id.eq(sid) & mlp.seed.eq(42)].set_index("row_id")
    winner = winner_name(ds, root)
    for name in dict.fromkeys((winner, *REPLAY)):
        if name == "mlp":
            pred = mlp.y_pred
        elif (root / f"reports/predictions/e1/{ds}_{name}_oof.csv").is_file():
            pred = pd.read_csv(root / f"reports/predictions/e1/{ds}_{name}_oof.csv").set_index("row_id").y_pred
        else:
            pred = candidates[candidates.candidate.eq(name)].set_index("row_id").y_pred
        out[name] = pred.reindex(out.index).to_numpy()
    if out.isna().any().any():
        raise ValueError(f"{ds}: thiếu dự đoán ngoài fold.")
    return out.astype(int), winner


def mlp_oof_proba(ds, root=ROOT):
    """Out-of-fold class probabilities of the chosen MLP, one frame per seed."""
    sid = approved_split_id(ds, root)
    frame = pd.read_csv(root / f"reports/predictions/mlp/{ds}_oof.csv")
    frame = frame[frame.split_id.eq(sid)]
    cols = sorted((c for c in frame if c.startswith("proba_")), key=lambda c: int(c.split("_")[1]))
    return {seed: part.set_index("row_id")[cols] for seed, part in frame.groupby("seed")}


def replay_errors(table, winner, codes):
    """Run every other model on the rows the incumbent gets wrong."""
    wrong = table[table[winner].ne(table.y_true)]
    others = [m for m in REPLAY if m != winner]
    rows = []
    for m in others:
        fixed = wrong[m].eq(wrong.y_true)
        rows.append(dict(model=m, oof_macro_f1=f1_score(table.y_true, table[m], labels=codes, average="macro"),
                         errors=int(table[m].ne(table.y_true).sum()), winner_errors_fixed=int(fixed.sum()),
                         share_fixed=fixed.mean()))
    correct_by = wrong[others].eq(wrong.y_true.to_numpy()[:, None])
    summary = dict(winner_errors=len(wrong), fixed_by_none=int((~correct_by.any(axis=1)).sum()),
                   fixed_by_majority=int((correct_by.sum(axis=1) > len(others) / 2).sum()),
                   oracle_errors=int((~table[[winner, *others]].eq(table.y_true.to_numpy()[:, None]).any(axis=1)).sum()))
    return pd.DataFrame(rows).sort_values("oof_macro_f1", ascending=False), summary


def error_overlap(table, models):
    """Jaccard index of the error sets: low values mean the models fail on different rows."""
    models = list(dict.fromkeys(models))
    wrong = {m: set(table.index[table[m].ne(table.y_true)]) for m in models}
    return pd.DataFrame([[len(wrong[a] & wrong[b]) / max(len(wrong[a] | wrong[b]), 1) for b in models] for a in models],
                        index=models, columns=models)


# ---------------------------------------------------------------- hardness

def neighbor_agreement(X_ref, y_ref, X_query=None, y_query=None, k=15):
    """Share of the k nearest train neighbours that carry the query row's label."""
    scaler = StandardScaler().fit(X_ref)
    ref = scaler.transform(X_ref)
    index = NearestNeighbors(n_neighbors=k + (X_query is None)).fit(ref)
    if X_query is None:
        _, nn = index.kneighbors(ref)
        nn, y_query = nn[:, 1:], y_ref
    else:
        _, nn = index.kneighbors(scaler.transform(X_query))
    return (y_ref[nn] == np.asarray(y_query)[:, None]).mean(axis=1)


def hardness_summary(agreement, wrong):
    frame = pd.DataFrame({"agreement": agreement, "group": np.where(wrong, "Sai", "Đúng")})
    out = frame.groupby("group").agg(n=("agreement", "size"), median_agreement=("agreement", "median"),
                                     share_minority=("agreement", lambda a: (a < 0.5).mean()))
    return out.reset_index()


# ---------------------------------------------------------------- explanations

def mlp_parts(model):
    """Return (scaler, torch network) of a FixedEpochMLP pickle."""
    return model.scaler, model.net.eval()


def integrated_gradients(net, x, direction, steps=64):
    """IG from the all-zero baseline (the train mean after scaling) to x.

    direction is an (n, classes) weight matrix; the explained output is logits @ direction.
    Returns (attributions, completeness gap)."""
    x = torch.as_tensor(x, dtype=torch.float32)
    direction = torch.as_tensor(direction, dtype=torch.float32)
    alphas = torch.linspace(0, 1, steps + 1)[:, None, None]
    path = (alphas * x[None]).detach().requires_grad_(True)
    logits = net(path.reshape(-1, x.shape[1])).reshape(steps + 1, x.shape[0], -1)
    grads, = torch.autograd.grad((logits * direction[None]).sum(), path)
    avg = (grads[:-1] + grads[1:]).mean(0) / 2
    attributions = (x * avg).detach().numpy()
    with torch.no_grad():
        delta = ((net(x) - net(torch.zeros_like(x))) * direction).sum(1).numpy()
    return attributions, attributions.sum(1) - delta


def grouped_permutation(model, X, y, groups, codes, repeats=30, seed=42):
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(X), labels=codes, average="macro")
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - f1_score(y, model.predict(shuffled), labels=codes, average="macro"))
        rows.append(dict(group=name, columns=len(cols), mean_drop=np.mean(drops), sd_drop=np.std(drops, ddof=1)))
    return pd.DataFrame(rows)


def xgb_contributions(model, X):
    booster = model.named_steps["model"].get_booster()
    values = booster.predict(DMatrix(X, nthread=4), pred_contribs=True, strict_shape=True)
    return values[:, :, :-1]   # (rows, output groups, features)


def explain_dataset(ds, root=ROOT, repeats=30):
    X, y, ids, _ = load_val(ds, root)
    names = labels_of(ds, root)
    codes = list(range(len(names)))
    sizes = size_columns(ds, root)
    groups = {"Kích thước": sizes, "Hình dạng": [c for c in X if c not in sizes]}
    models = {m: load_model(ds, m, root) for m in EXPLAINED}
    perm, grouped = {}, []
    # A callable scorer also accepts the plain FixedEpochMLP object.
    scorer = lambda est, data, target: f1_score(target, est.predict(data), labels=codes, average="macro")
    for m, est in models.items():
        result = permutation_importance(est, X, y, scoring=scorer, n_repeats=repeats, random_state=42, n_jobs=1)
        perm[m] = pd.Series(result.importances_mean, index=X.columns)
        grouped.append(grouped_permutation(est, X, y, groups, codes, repeats).assign(model=m))
    scaler, net = mlp_parts(models["mlp"])
    xs = scaler.transform(X)
    with torch.no_grad():
        pred = net(torch.tensor(xs, dtype=torch.float32)).argmax(1).numpy()
    ig, gap = integrated_gradients(net, xs, np.eye(len(codes))[pred])
    shap = xgb_contributions(models["xgb"], X)
    importance = pd.DataFrame({
        "perm_winner": perm["winner"], "perm_svm": perm["svm"], "perm_xgb": perm["xgb"], "perm_mlp": perm["mlp"],
        "ig_mlp": pd.Series(np.abs(ig).mean(0), index=X.columns),
        "treeshap_xgb": pd.Series(np.abs(shap).sum(1).mean(0), index=X.columns)})
    importance.index.name = "feature"
    ranks = importance.rank(ascending=False)
    rho = pd.DataFrame([[spearmanr(importance[a], importance[b]).statistic for b in importance] for a in importance],
                       index=importance.columns, columns=importance.columns)
    grouped = pd.concat(grouped, ignore_index=True)
    folder = root / "reports/tables/interpret"
    csv(folder / f"{ds}_importance.csv", importance.reset_index())
    csv(folder / f"{ds}_rank_spearman.csv", rho.rename_axis("method").reset_index())
    csv(folder / f"{ds}_group_permutation.csv", grouped)
    return dict(importance=importance, ranks=ranks, rho=rho, grouped=grouped, ig=ig, ig_gap=gap, shap=shap,
                X=X, y=y, ids=ids, models=models, names=names, xs=xs, mlp_pred=pred)


# ---------------------------------------------------------------- local explanations

def local_explanations(ds, info, root=ROOT, per_pair=3):
    """Explain the incumbent's most frequent val mistake with IG (MLP) and TreeSHAP (XGBoost)."""
    X, y, ids, names = info["X"], info["y"], info["ids"], info["names"]
    winner = info["models"]["winner"]
    pred = winner.predict(X)
    wrong = np.flatnonzero(pred != y)
    if not len(wrong):
        return None
    pairs = pd.Series(list(zip(y[wrong], pred[wrong]))).value_counts()
    a, b = pairs.index[0]
    rows = [i for i in wrong if y[i] == a and pred[i] == b]
    Xtr, ytr, _, _ = load_train(ds, root)
    agree = neighbor_agreement(Xtr, ytr, X.iloc[rows], y[rows])
    order = np.argsort(agree, kind="stable")[:per_pair]
    picked = [rows[i] for i in order]
    scaler, net = mlp_parts(info["models"]["mlp"])
    direction = np.zeros((len(picked), len(names)))
    direction[:, b], direction[:, a] = 1, -1
    ig, _ = integrated_gradients(net, info["xs"][picked], direction)
    shap = info["shap"][picked]
    shap_push = shap[:, 0, :] * (1 if b == 1 else -1) if shap.shape[1] == 1 else shap[:, b, :] - shap[:, a, :]
    with torch.no_grad():
        p_mlp = net(torch.tensor(info["xs"][picked], dtype=torch.float32)).softmax(1).numpy()
    table = pd.DataFrame({"row_id": ids[picked], "nhãn_thật": names[a], "dự_đoán": names[b],
                          "mlp_dự_đoán": [names[k] for k in p_mlp.argmax(1)], "mlp_p_thật": p_mlp[:, a],
                          "láng_giềng_cùng_nhãn": agree[order]})
    fig, axes = plt.subplots(len(picked), 2, figsize=(10, 2.6 * len(picked)), layout="constrained", squeeze=False)
    for r in range(len(picked)):
        for c, (values, title) in enumerate(((ig[r], "MLP · Integrated Gradients"), (shap_push[r], "XGBoost · TreeSHAP"))):
            s = pd.Series(values, index=X.columns)
            s = s.reindex(s.abs().sort_values().index)[-7:]
            axes[r, c].barh(s.index, s.values, color=np.where(s.values > 0, "#c0392b", "#2e86ab"))
            axes[r, c].axvline(0, color="#333", lw=.6)
            axes[r, c].set_title(f"row_id {ids[picked[r]]} · {title}", fontsize=9)
    fig.suptitle(f"{ds}: thật {names[a]}, đoán {names[b]}. Thanh đỏ đẩy về {names[b]}, xanh kéo về {names[a]}", fontsize=10)
    path = root / f"reports/figures/interpret/{ds}_local.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    csv(root / f"reports/tables/interpret/{ds}_local.csv", table)
    return table, path, (names[a], names[b])


# ---------------------------------------------------------------- figures

def plot_importance(ds, importance, root=ROOT):
    share = importance.clip(lower=0)
    share = share / share.sum()
    order = share.mean(1).sort_values().index
    top = order[-min(10, len(order)):]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(top) + 1.4), layout="constrained")
    labels = {"perm_winner": "Hoán vị · mô hình chốt", "perm_svm": "Hoán vị · SVM", "perm_xgb": "Hoán vị · XGBoost",
              "perm_mlp": "Hoán vị · MLP", "ig_mlp": "IG · MLP", "treeshap_xgb": "TreeSHAP · XGBoost"}
    width = 0.8 / len(share.columns)
    for k, col in enumerate(share.columns):
        ax.barh(np.arange(len(top)) + k * width, share.loc[top, col], height=width, label=labels[col])
    ax.set_yticks(np.arange(len(top)) + 0.4 - width / 2, top)
    ax.set(xlabel="Tỷ trọng tầm quan trọng (chuẩn hóa tổng = 1 theo từng phương pháp)", title=f"{ds} · validation")
    ax.legend(fontsize=7, loc="lower right")
    path = root / f"reports/figures/interpret/{ds}_importance.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_projection(ds, root=ROOT):
    """LDA learnt on train; validation rows drawn with the incumbent's mistakes marked."""
    Xtr, ytr, _, _ = load_train(ds, root)
    X, y, _, _ = load_val(ds, root)
    names = labels_of(ds, root)
    pred = load_model(ds, "winner", root).predict(X)
    scaler = StandardScaler().fit(Xtr)
    lda = LinearDiscriminantAnalysis().fit(scaler.transform(Xtr), ytr)
    z = lda.transform(scaler.transform(X))
    wrong = pred != y
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    if z.shape[1] == 1:
        bins = np.linspace(z.min(), z.max(), 40)
        for c, color in zip(range(2), ("#1f77b4", "#ff7f0e")):
            ax.hist(z[y == c, 0], bins=bins, alpha=.45, color=color, label=f"{names[c]} (thật)")
            ax.plot(z[(y == c) & wrong, 0], np.full(((y == c) & wrong).sum(), -1.5), "x", color=color, ms=7,
                    mew=1.6, label=f"{names[c]} bị đoán sai")
        ax.set(xlabel="Trục LDA (học trên train)", ylabel="Số mẫu val")
    else:
        palette = plt.get_cmap("tab10")
        for c in range(len(names)):
            m = y == c
            ax.scatter(z[m, 0], z[m, 1], s=6, alpha=.35, color=palette(c), label=names[c])
        ax.scatter(z[wrong, 0], z[wrong, 1], s=34, facecolors="none", edgecolors="black", lw=.9, label="Đoán sai")
        ax.set(xlabel="LDA 1", ylabel="LDA 2")
    ax.set_title(f"{ds} · validation chiếu lên không gian LDA")
    ax.legend(fontsize=7, markerscale=1.5)
    path = root / f"reports/figures/interpret/{ds}_lda.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_hardness(results, root=ROOT):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.2), layout="constrained", squeeze=False)
    for ax, (ds, (agree, wrong)) in zip(axes[0], results.items()):
        bins = np.linspace(0, 1, 16)
        ax.hist(agree[~wrong], bins=bins, density=True, alpha=.6, color=COLORS["Đúng"], label="Đoán đúng")
        ax.hist(agree[wrong], bins=bins, density=True, alpha=.6, color=COLORS["Sai"], label="Đoán sai")
        ax.axvline(.5, ls=":", color="#333")
        ax.set(title=ds, xlabel="Tỷ lệ 15 láng giềng cùng nhãn")
    axes[0, 0].set_ylabel("Mật độ (OOF trên train)")
    axes[0, -1].legend(fontsize=8)
    path = root / "reports/figures/interpret/hardness.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
