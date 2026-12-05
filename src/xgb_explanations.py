"""Explain the frozen XGBoost configuration on stratified validation samples."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import DMatrix

from src.data import load_train, load_folds
from src.pipelines import make_pipeline
from src.source import ROOT
from src.splits import save
from src.stacking_dev import locked_settings


def explain_xgb(dataset, root=ROOT):
    cfg = locked_settings(dataset, root)["datasets"][dataset]
    X, y, ids, labels = load_train(dataset, root)
    ref = pd.read_csv(root / f"reports/predictions/e1/{dataset}_xgb_oof.csv").set_index("row_id", verify_integrity=True)
    all_contributions = []
    for fold, (tr, va) in enumerate(load_folds(dataset, root)):
        take = va
        if len(va) > 128:
            take, _ = train_test_split(va, train_size=128, random_state=42, stratify=y[va])
        model = make_pipeline("xgb", cfg["models"]["xgb"], len(labels)).fit(X.iloc[tr], y[tr])
        expected = ref.loc[ids[take]]
        np.testing.assert_array_equal(expected.fold, np.full(len(take), fold))
        np.testing.assert_array_equal(expected.y_true, y[take])
        np.testing.assert_array_equal(expected.y_pred, model.predict(X.iloc[take]))
        booster = model.named_steps["model"].get_booster()
        matrix = DMatrix(X.iloc[take], nthread=4)
        values = booster.predict(matrix, pred_contribs=True, strict_shape=True)
        margin = booster.predict(matrix, output_margin=True, strict_shape=True)
        np.testing.assert_allclose(values.sum(axis=2), margin, rtol=1e-4, atol=1e-4)
        for group in range(values.shape[1]):
            frame = pd.DataFrame(values[:, group, :-1], columns=X.columns)
            frame.insert(0, "output_class", labels[str(1 if len(labels) == 2 else group)])
            frame.insert(0, "row_id", ids[take])
            frame.insert(0, "fold", fold)
            all_contributions.append(frame)
    contributions = pd.concat(all_contributions, ignore_index=True)
    contributions.insert(0, "split_id", cfg["split_id"])
    folder = root / "reports/tables/shap_dev"
    save(folder / f"{dataset}_contributions.csv", contributions.to_csv(index=False).encode())
    ranking = contributions[X.columns].abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
    save(folder / f"{dataset}_importance.csv", ranking.rename_axis("feature").to_csv().encode())
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ranking.head(7).sort_values().plot.barh(ax=ax, color="#216969")
    ax.set(xlabel="Trung bình |SHAP| trên điểm thô", ylabel="", title=f"{dataset} · XGBoost trên validation")
    fig_folder = root / "reports/figures/shap_dev"
    fig_folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_folder / f"{dataset}_importance.png", dpi=150)
    plt.close(fig)
    return ranking, contributions.row_id.nunique()
