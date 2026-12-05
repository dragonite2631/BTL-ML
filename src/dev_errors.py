"""Compare development candidates and explain errors using one prediction per row."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.data import load_train, load_folds
from src.source import ROOT
from src.splits import save
from src.stacking_dev import locked_settings


def draw_confusion(counts, names, dataset, winner, path, scope="CV5 trên train"):
    fractions = counts / counts.sum(axis=1, keepdims=True)
    size = 7 if len(names) > 2 else 4.8
    fig, ax = plt.subplots(figsize=(size + 1, size), layout="constrained")
    heat = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(counts):
        ax.text(j, i, f"{n}\n{fractions[i,j]:.1%}", ha="center", va="center",
                fontsize=9, color="white" if fractions[i,j] > .55 else "#203043")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thật", title=f"{dataset} · {winner} · {scope}")
    fig.colorbar(heat, ax=ax, label="Tỷ lệ theo nhãn thật")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def compare_errors(dataset, root=ROOT):
    cfg = locked_settings(dataset, root)["datasets"][dataset]
    X, y, ids, labels = load_train(dataset, root)
    folds = load_folds(dataset, root)
    true_fold = np.empty(len(ids), dtype=int)
    for fold, (_, va) in enumerate(folds):
        true_fold[va] = fold
    expected = pd.DataFrame({"row_id": ids, "fold": true_fold, "y_true": y}).set_index("row_id").sort_index()
    e1 = pd.read_csv(root / "reports/tables/e1/g3_model_summary.csv")
    e1 = e1[e1.dataset.eq(dataset)].set_index("model")
    advanced = pd.read_csv(root / f"reports/tables/candidates/{dataset}_ranking.csv").set_index("candidate")
    candidates = pd.read_csv(root / f"reports/predictions/candidates/{dataset}_oof.csv")
    if set(advanced.split_id) != {cfg["split_id"]} or set(candidates.split_id) != {cfg["split_id"]}:
        raise ValueError("Dự đoán thuộc bộ chia khác G3.")
    predictions = {}
    reference_scores = dict(e1.macro_f1)
    reference_scores.update(advanced.loc[~advanced.index.str.startswith("drop_"), "macro_f1"])
    fold_table = {}
    codes = sorted(map(int, labels))
    for name, score in reference_scores.items():
        if name in e1.index:
            data = pd.read_csv(root / f"reports/predictions/e1/{dataset}_{name}_oof.csv")
        else:
            data = candidates[candidates.candidate.eq(name)]
        data = data.set_index("row_id", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(data[["fold", "y_true"]], expected)
        if not data.y_pred.isin(codes).all():
            raise ValueError(f"{name}: nhãn dự đoán ngoài bảng mã.")
        by_fold = [f1_score(part.y_true, part.y_pred, labels=codes, average="macro")
                   for _, part in data.groupby("fold", sort=True)]
        np.testing.assert_allclose(np.mean(by_fold), score, rtol=0, atol=1e-12)
        fold_table[name] = by_fold
        predictions[name] = data.y_pred
    per_fold = pd.DataFrame(fold_table).rename_axis("fold")
    leaderboard = per_fold.agg(["mean", "std"]).T.rename(columns={"mean":"macro_f1", "std":"sd_fold"})
    leaderboard = leaderboard.sort_values("macro_f1", ascending=False, kind="stable")
    winner = leaderboard.index[0]
    baseline = e1.macro_f1.idxmax()
    chosen = predictions[winner]
    reference = predictions[baseline]
    overview = expected.assign(y_pred=chosen, reference_pred=reference)
    counts = confusion_matrix(overview.y_true, chosen, labels=codes)
    names = [labels[str(c)] for c in codes]
    precision, recall, f1, support = precision_recall_fscore_support(
        overview.y_true, chosen, labels=codes, zero_division=0)
    classes = pd.DataFrame(dict(label=names, support=support, precision=precision, recall=recall, f1=f1))
    np.testing.assert_array_equal(counts.sum(axis=1), support)
    assert counts.sum() == len(overview) and counts.trace() == overview.y_true.eq(chosen).sum()
    table_dir = root / "reports/tables/error_dev"
    wrong = overview[overview.y_true.ne(chosen)].copy()
    pair_counts = wrong.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False)
    wrong["pair_count"] = [pair_counts.at[pair] for pair in zip(wrong.y_true, wrong.y_pred)]
    X = X.set_axis(ids)
    # Sample frequent error directions in rotation; use source ID to break ties.
    wrong = wrong.reset_index().sort_values(["pair_count","y_true","y_pred","row_id"], ascending=[False,True,True,True])
    wrong["within_pair"] = wrong.groupby(["y_true","y_pred"]).cumcount()
    examples = wrong.sort_values(["within_pair","pair_count","row_id"], ascending=[True,False,True]).head(15).copy()
    for col in ("y_true", "y_pred", "reference_pred"):
        examples[col] = examples[col].map(dict(zip(codes, names)))
    examples = examples.join(X, on="row_id").drop(columns="within_pair")
    fold_delta = per_fold[winner] - per_fold[baseline]
    info = dict(dataset=dataset, winner=winner, baseline=baseline, macro_f1=per_fold[winner].mean(),
                baseline_f1=per_fold[baseline].mean(), delta=fold_delta.mean(), wins=int((fold_delta > 0).sum()),
                total=len(overview), errors=len(wrong), fixed=int((reference.ne(overview.y_true) & chosen.eq(overview.y_true)).sum()),
                new_errors=int((reference.eq(overview.y_true) & chosen.ne(overview.y_true)).sum()))
    remarks = f"**{winner}** đạt macro-F1 trung bình **{info['macro_f1']:.4f}**. So với {baseline} ở G3, mức thay đổi là {info['delta']:+.4f}. Có {len(wrong)}/{len(overview)} dự đoán sai."
    if not wrong.empty:
        a, b = pair_counts.index[0]
        pair_total = int(counts[a,b] + counts[b,a])
        remarks += (f" Chiều nhầm phổ biến nhất là **{labels[str(a)]} → {labels[str(b)]}** "
                    f"({counts[a,b]}/{support[a]} mẫu thật {labels[str(a)]}, {counts[a,b]/support[a]:.1%}). "
                    f"Chiều ngược lại có {counts[b,a]}/{support[b]} mẫu. Hai chiều chiếm {pair_total/len(wrong):.1%} tổng số lỗi.")
        area = X["Area"].reindex(overview.index)
        mistaken = area[overview.y_true.eq(a) & chosen.eq(b)]
        correct = area[overview.y_true.eq(a) & chosen.eq(a)]
        if len(correct):
            remarks += (f" Trong lớp thật {labels[str(a)]}, diện tích trung vị của nhóm bị đoán thành "
                        f"{labels[str(b)]} là {mistaken.median():,.1f} pixel, và của nhóm đoán đúng là "
                        f"{correct.median():,.1f} pixel. Đây là khác biệt mô tả trên các mẫu quan sát.")
    weakest = classes.loc[classes.recall.idxmin()]
    remarks += f" Lớp có recall thấp nhất là {weakest.label} ({weakest.recall:.1%}, {weakest.support} mẫu)."
    remarks += f" So từng mẫu với {baseline}, mô hình sửa được {info['fixed']} lỗi cũ và phát sinh {info['new_errors']} lỗi mới."
    out = {"leaderboard": leaderboard.rename_axis("model").reset_index(), "per_fold":per_fold.reset_index(),
           "class_metrics": classes, "confusion": pd.DataFrame(counts, index=names, columns=names).rename_axis("nhãn thật").reset_index(),
           "examples": examples, "summary": pd.DataFrame([info])}
    for name, frame in out.items():
        save(table_dir / f"{dataset}_{name}.csv", frame.to_csv(index=False, lineterminator="\n").encode())
    imagepath = root / f"reports/figures/error_dev/{dataset}_confusion.png"
    draw_confusion(counts, names, dataset, winner, imagepath)
    return out, remarks, imagepath
