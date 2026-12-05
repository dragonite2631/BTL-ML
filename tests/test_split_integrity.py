import json

import numpy as np
import pytest

from src.data import load_train, load_folds
from src.splits import split_dataset


def test_split_covers_clean_rows_and_reproduces_cv(sample_project):
    first = split_dataset("rice", sample_project)
    assert first == split_dataset("rice", sample_project)
    assert set(first["train_row_ids"]).isdisjoint(first["test_row_ids"])
    assert set(first["train_row_ids"]) | set(first["val_row_ids"]) | set(first["test_row_ids"]) == set(range(0, 400, 2))
    assert first["counts"]["train"]["total"] == 128
    assert first["checks"]["feature_overlap"] == 0
    assert first["checks"]["max_class_ratio_delta_pp"] < 2
    assert first["counts"]["val"]["total"] == 32
    assert first["counts"]["test"]["total"] == 40
    assert set(first["val_row_ids"]).isdisjoint(first["train_row_ids"] + first["test_row_ids"])
    assert not list((sample_project / "data").rglob("*.json"))
    _, _, ids, _ = load_train("rice", sample_project)
    seen = []
    for train, validation in load_folds("rice", sample_project):
        assert set(train).isdisjoint(validation)
        assert set(train) | set(validation) == set(range(len(ids)))
        seen.extend(ids[validation])
    assert np.array_equal(np.sort(seen), np.sort(ids))


def test_train_rejects_changed_manifest(sample_project):
    manifest = split_dataset("rice", sample_project)
    manifest["cv_seed"] = 101
    path = sample_project / "reports/metadata/splits" / "rice_split.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="split_id"):
        load_train("rice", sample_project)
