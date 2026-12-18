"""Audit MLP fold outputs and compare them to the incumbents chosen from the CV5 error comparison."""

import json
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data import approved_split_id, load_train, load_folds
from src.mlp_cv import GRID, SEEDS
from src.source import ROOT
from src.splits import save


def evaluate_results(ds, runs, chosen, folder, root=ROOT):
    sid = approved_split_id(ds, root)
    _, y, ids, labels = load_train(ds, root)
    codes = sorted(map(int, labels))
    folds = load_folds(ds, root)
    previous = pd.read_csv(root / "reports/tables/error_dev/selected_models.csv").set_index("dataset").loc[ds]
    leader = previous.winner
    base_path = root / f"reports/predictions/e1/{ds}_{leader}_oof.csv"
    if base_path.is_file():
        base = pd.read_csv(base_path)
    else:
        base = pd.read_csv(root / f"reports/predictions/candidates/{ds}_oof.csv")
        base = base[base.candidate.eq(leader) & base.split_id.eq(sid)]
    base = base.set_index("row_id", verify_integrity=True)
    assert sorted(base.index) == sorted(ids)
    prior_folds = pd.read_csv(root / f"reports/tables/error_dev/{ds}_per_fold.csv").set_index("fold")[leader]
    np.testing.assert_allclose(prior_folds.mean(), previous.macro_f1, atol=1e-12, rtol=0)
    assert set(runs.split_id) == {sid} and set(runs.dataset) == {ds}
    assert not runs.duplicated(["config","seed","fold"]).any()
    grid = runs[runs.seed.eq(42)].groupby("config", sort=False).agg(
        macro_f1=("macro_f1","mean"), sd_fold=("macro_f1","std"), folds=("fold","count"))
    assert len(grid) == len(GRID) and grid.folds.eq(5).all() and grid.macro_f1.idxmax() == chosen
    assert len(runs) == (len(GRID) + len(SEEDS) - 1) * 5
    selected = runs[runs.config.eq(chosen)]
    assert set(selected.seed) == set(SEEDS) and selected.groupby("seed").fold.nunique().eq(5).all()

    paired, predictions, histories = [], [], []
    for r in runs.itertuples():
        tr, va = folds[r.fold]
        with ZipFile(folder / f"{r.config}_s{r.seed}_f{r.fold}.zip") as z:
            oof = pd.read_csv(z.open("oof.csv"))
            curve = pd.read_csv(z.open("history.csv"))
            stop = json.loads(z.read("early_stop_ids.json"))
        assert len(stop) == len(set(stop)) == r.n_early_stop
        assert set(stop) <= set(ids[tr]) and set(ids[tr]).isdisjoint(ids[va])
        assert r.n_optimization + len(stop) == len(tr) == r.n_available
        np.testing.assert_array_equal(oof.row_id, ids[va])
        np.testing.assert_array_equal(oof.y_true, y[va])
        prob = oof[[f"proba_{c}" for c in codes]].to_numpy()
        np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-6)
        assert np.isfinite(prob).all() and np.all(prob >= 0)
        np.testing.assert_array_equal(prob.argmax(axis=1), oof.y_pred)
        score = f1_score(oof.y_true, oof.y_pred, labels=codes, average="macro")
        np.testing.assert_allclose(score, r.macro_f1, atol=1e-12, rtol=0)
        assert len(curve) == r.epochs and curve.loc[curve.early_stop_loss.idxmin(), "epoch"] == r.best_epoch
        if r.config != chosen:
            continue
        compare = base.loc[oof.row_id]
        np.testing.assert_array_equal(compare.y_true, oof.y_true)
        assert compare.fold.eq(r.fold).all()
        leader_f1 = f1_score(compare.y_true, compare.y_pred, labels=codes, average="macro")
        np.testing.assert_allclose(leader_f1, prior_folds.at[r.fold], atol=1e-12, rtol=0)
        paired.append(dict(seed=r.seed, fold=r.fold, config=chosen, leader=leader, mlp_f1=score,
                           leader_f1=leader_f1, delta=score-leader_f1, best_epoch=r.best_epoch))
        predictions.append(oof.assign(seed=r.seed, fold=r.fold, config=chosen, split_id=sid, leader_pred=compare.y_pred.to_numpy()))
        histories.append(curve.assign(seed=r.seed, fold=r.fold))

    paired = pd.DataFrame(paired)
    oof = pd.concat(predictions, ignore_index=True)
    assert not oof.duplicated(["row_id","seed"]).any() and oof.groupby("seed").size().eq(len(ids)).all()
    curves = pd.concat(histories, ignore_index=True)
    by_seed = paired.groupby("seed").agg(macro_f1=("mlp_f1","mean"), sd_fold=("mlp_f1","std"),
        leader_f1=("leader_f1","mean"), delta=("delta","mean"), wins=("delta",lambda d: int((d > 1e-12).sum())),
        ties=("delta",lambda d: int((d.abs() <= 1e-12).sum())))
    primary = by_seed.loc[42]
    info = dict(dataset=ds, split_id=sid, config=chosen, leader=leader, leader_f1=primary.leader_f1,
                mlp_f1_seed42=primary.macro_f1, delta_seed42=primary.delta, wins=int(primary.wins), ties=int(primary.ties),
                mlp_mean_seeds=by_seed.macro_f1.mean(), sd_between_seeds=by_seed.macro_f1.std(),
                seeds_above_leader=int((by_seed.delta > 1e-12).sum()), refit_epochs=int(np.ceil(selected.best_epoch.median())))
    tables = root / "reports/tables/mlp"
    for name, frame in (("grid", grid.reset_index()), ("folds", runs), ("comparison", paired),
                        ("seeds", by_seed.reset_index()), ("loss", curves)):
        save(tables / f"{ds}_{name}.csv", frame.to_csv(index=False, lineterminator="\n").encode())
    save(root / f"reports/predictions/mlp/{ds}_oof.csv", oof.to_csv(index=False, lineterminator="\n").encode())
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), sharey=True, layout="constrained")
    for fold, ax in enumerate(axes):
        run = curves[curves.seed.eq(42) & curves.fold.eq(fold)]
        ax.plot(run.epoch, run.train_loss, label="Huấn luyện", color="#147773")
        ax.plot(run.epoch, run.early_stop_loss, label="Dừng sớm", color="#a45a1b")
        ax.axvline(int(paired.loc[paired.seed.eq(42) & paired.fold.eq(fold), "best_epoch"].iloc[0]),
                   linestyle=":", color="#555555", label="Epoch chọn")
        ax.set(title=f"Fold {fold}", xlabel="Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[-1].legend(fontsize=7)
    fig.suptitle(f"{ds} · {chosen} · seed 42")
    fig_path = root / f"reports/figures/mlp/{ds}_loss.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return info, grid, paired, by_seed, fig_path
