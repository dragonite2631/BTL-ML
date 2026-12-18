"""Train-only summaries and plots for notebook 1 (data exploration)."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import approved_split_id, load_train
from src.source import ROOT


def _development_summary(X, y, row_ids, labels):
    counts = pd.Series(y).value_counts().sort_index()
    classes = pd.DataFrame({"label": [labels[str(code)] for code in counts.index], "n": counts.values})
    classes["percent"] = 100 * classes["n"] / len(X)
    stats = X.describe(percentiles=[0.25, 0.5, 0.75]).T
    iqr = stats["75%"] - stats["25%"]
    stats["iqr"] = iqr
    stats["iqr_flags"] = ((X < (stats["25%"] - 1.5 * iqr)) | (X > (stats["75%"] + 1.5 * iqr))).sum()
    corr = X.corr()
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper & corr.abs().gt(0.95)).stack().dropna().rename("pearson_r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "pearson_r"]
    pairs = pairs.sort_values("pearson_r", key=lambda values: values.abs(), ascending=False)
    design = ((X - X.mean()) / X.std(ddof=0).replace(0, np.nan)).fillna(0).to_numpy(dtype=float)
    vif = []
    for index, name in enumerate(X.columns):
        current = design[:, index]
        others = np.delete(design, index, axis=1)
        fitted = others @ np.linalg.lstsq(others, current, rcond=None)[0]
        residual = np.square(current - fitted).sum()
        variance = np.square(current).sum()
        vif.append((name, variance / residual if residual > 1e-10 and variance else np.inf))
    assert pd.Index(row_ids).is_unique and classes["n"].sum() == len(X)
    return classes, stats, corr, pairs, pd.DataFrame(vif, columns=["feature", "vif"])


def _save_figures(dataset, X, y, labels, classes, corr, folder):
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{dataset}_{key}.png" for key in ("classes", "distributions", "pearson")]
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.bar(classes["label"], classes["n"], color="#246C70")
    ax.set(ylabel="Số mẫu", title=f"{dataset} — Phân bố lớp trên train")
    ax.tick_params(axis="x", rotation=25)
    fig.savefig(paths[0], dpi=160)
    plt.close(fig)

    selected = [name for name in ("Area", "Perimeter", "Eccentricity", "Extent") if name in X]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for column, ax in zip(selected, axes.flat):
        edges = np.histogram_bin_edges(X[column], bins=20)
        for code, label in labels.items():
            ax.hist(X.loc[y == int(code), column], bins=edges, histtype="step", density=True, label=label)
        ax.set_title(column)
        ax.set_ylabel("Mật độ")
    if selected:
        axes.flat[0].legend(fontsize=7, ncol=2 if len(labels) > 3 else 1)
    fig.suptitle(f"{dataset} — Đặc trưng theo lớp trên train")
    fig.savefig(paths[1], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_title(f"{dataset} — Tương quan Pearson trên train")
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.savefig(paths[2], dpi=160)
    plt.close(fig)
    return paths


def run_eda(dataset, root=ROOT):
    root = Path(root)
    approved_split_id(dataset, root)
    X, y, row_ids, labels = load_train(dataset, root)
    classes, stats, corr, pairs, vif = _development_summary(X, y, row_ids, labels)

    tables = root / "reports" / "tables" / "eda"
    tables.mkdir(parents=True, exist_ok=True)
    for suffix, frame, keep_index in (
        ("classes", classes, False), ("variables", stats, True), ("pearson", corr, True),
        ("strong_pairs", pairs, False), ("vif", vif, False),
    ):
        frame.to_csv(tables / f"{dataset}_{suffix}.csv", index=keep_index)
    paths = _save_figures(dataset, X, y, labels, classes, corr, root / "reports" / "figures" / "eda")

    largest = classes.loc[classes["n"].idxmax()]
    smallest = classes.loc[classes["n"].idxmin()]
    most_flagged = stats["iqr_flags"].idxmax()
    strongest = (
        f"Cặp mạnh nhất là {pairs.iloc[0]['feature_a']} và {pairs.iloc[0]['feature_b']} "
        f"(r={pairs.iloc[0]['pearson_r']:.5f})." if len(pairs) else "Không có cặp vượt ngưỡng |r| > 0,95."
    )
    class_text = (
        f"Lớp lớn nhất là {largest['label']} ({largest['percent']:.2f}%), nhỏ nhất là "
        f"{smallest['label']} ({smallest['percent']:.2f}%)."
        if largest["n"] > smallest["n"] else "Các lớp trong train có cùng số mẫu."
    )
    area = X["Area"].groupby(pd.Index([labels[str(code)] for code in y], name="label")).quantile([0.25, 0.5, 0.75]).unstack()
    area.columns = ["q1", "median", "q3"]
    area.to_csv(tables / f"{dataset}_area_by_class.csv")
    left, right = min(combinations(area.index, 2), key=lambda pair: abs(area.at[pair[0], "median"] - area.at[pair[1], "median"]))
    overlap = min(area.at[left, "q3"], area.at[right, "q3"]) >= max(area.at[left, "q1"], area.at[right, "q1"])
    comparison = "giao nhau" if overlap else "tách biệt"
    findings = (
        f"**{dataset}.** Train có {len(X):,} mẫu và {X.shape[1]} đặc trưng. {class_text} "
        f"Quy tắc IQR đánh dấu nhiều nhất ở {most_flagged} ({int(stats.loc[most_flagged, 'iqr_flags'])} mẫu). "
        f"{strongest} VIF cao gợi ý cần thận trọng khi diễn giải từng biến tương quan. "
        f"Trung vị Area gần nhau nhất ở {left} ({area.at[left, 'median']:,.1f}) và {right} "
        f"({area.at[right, 'median']:,.1f}). Khoảng tứ phân vị của hai lớp {comparison}. "
        + (f"Giả thuyết cần kiểm trên dự đoán ngoài fold là {left} và {right} có thể dễ nhầm khi chỉ dùng Area."
           if overlap else f"Giả thuyết cần kiểm trên dự đoán ngoài fold là Area góp phần phân biệt {left} và {right}.")
    )
    logs = root / "reports" / "logs" / "eda"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{dataset}.md").write_text(findings + "\n", encoding="utf-8")
    return classes, stats, pairs, vif, paths, findings
