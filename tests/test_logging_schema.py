import json

import pandas as pd
from sklearn.metrics import f1_score

from src import baselines
from src.splits import split_dataset


def test_e1_metrics_match_oof_and_completed_run_can_resume(sample_project, monkeypatch):
    root = sample_project
    manifest = split_dataset("rice", root)
    (root / "configs").mkdir()
    (root / "configs/search_space.yaml").write_text("dummy: {strategy: [most_frequent]}\n")
    (root / "requirements.txt").write_text("fixture")
    first = baselines.run_group("rice", ["dummy"], root)
    scores = pd.read_csv(root / "reports/tables/e1/rice_dummy_folds.csv")
    assert scores.columns.tolist() == baselines.SCHEMA
    oof = pd.read_csv(root / "reports/predictions/e1/rice_dummy_oof.csv")
    assert oof.row_id.is_unique and set(oof.row_id) == set(manifest["train_row_ids"])
    for fold, part in oof.groupby("fold"):
        row = scores[(scores.fold == fold) & (scores.metric == "macro_f1")].iloc[0]
        assert abs(row.value - f1_score(part.y_true, part.y_pred, average="macro")) < 1e-12

    def must_resume(*args, **kwargs):
        raise AssertionError("Completed configuration was trained twice")

    monkeypatch.setattr(baselines, "evaluate", must_resume)
    again = baselines.run_group("rice", ["dummy"], root)
    pd.testing.assert_frame_equal(first, again)
