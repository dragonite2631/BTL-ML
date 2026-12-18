import pytest

from src.data import load_train, load_test
from src.splits import split_dataset


def test_test_gate_denies_before_io(tmp_path, monkeypatch):
    for value in (None, "0", "true"):
        if value is None:
            monkeypatch.delenv("FINAL_EVAL", raising=False)
        else:
            monkeypatch.setenv("FINAL_EVAL", value)
        with pytest.raises(PermissionError):
            load_test("rice", tmp_path)


def test_train_is_independent_of_test_file(sample_project, monkeypatch):
    manifest = split_dataset("rice", sample_project)
    test = sample_project / "data" / "splits" / "test" / "rice.csv"
    monkeypatch.setenv("FINAL_EVAL", "1")
    assert load_test("rice", sample_project)[2].tolist() == manifest["test_row_ids"]
    test.unlink()
    assert load_train("rice", sample_project)[2].tolist() == manifest["train_row_ids"]


def test_final_predictions_replay_without_test_or_model(sample_project, monkeypatch):
    import joblib
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from src import final_evaluation
    from src.splits import sha256

    root = sample_project
    manifest = split_dataset("rice", root)
    X, y, _, _ = load_train("rice", root)
    model_path = root / "frozen.pkl"
    joblib.dump(DummyClassifier().fit(X, y), model_path)
    (root / "configs").mkdir()
    selection_path = root / "configs/final_test_models.csv"
    pd.DataFrame([dict(dataset="rice", model="dummy", split_id=manifest["split_id"],
                       model_file=model_path.name, model_sha256=sha256(model_path.read_bytes()),
                       test_sha256=manifest["test_sha256"])]).to_csv(selection_path, index=False)
    monkeypatch.setattr(final_evaluation, "DATASETS", {"rice"})
    monkeypatch.delenv("FINAL_EVAL", raising=False)
    with pytest.raises(PermissionError):
        final_evaluation.final_predictions(root)
    monkeypatch.setenv("FINAL_EVAL", "1")
    _, expected = final_evaluation.final_predictions(root)
    assert expected["rice"].row_id.tolist() == manifest["test_row_ids"]

    monkeypatch.delenv("FINAL_EVAL")
    model_path.unlink()
    (root / "data/splits/test/rice.csv").unlink()
    _, replay = final_evaluation.final_predictions(root)
    pd.testing.assert_frame_equal(expected["rice"], replay["rice"])

    path = root / "reports/predictions/test/rice.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        final_evaluation.final_predictions(root)
    selection_path.write_bytes(selection_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Danh sách chốt"):
        final_evaluation.final_predictions(root)


def test_freeze_final_models_writes_once(tmp_path):
    import shutil
    import pandas as pd
    from src.final_evaluation import freeze_final_models
    from src.source import ROOT

    registry = pd.read_csv(ROOT / "models/index.csv")
    chosen = registry[registry.selected_by_train_cv.astype(bool)]
    if not all((ROOT / f).is_file() for f in chosen.file):
        pytest.skip("Cần chạy notebook 5 để có các mô hình đã fit.")
    (tmp_path / "configs").mkdir()
    shutil.copytree(ROOT / "reports/metadata/splits", tmp_path / "reports/metadata/splits")
    (tmp_path / "models").mkdir()
    shutil.copy(ROOT / "models/index.csv", tmp_path / "models/index.csv")
    for f in chosen.file:
        shutil.copy(ROOT / f, tmp_path / f)
    table = freeze_final_models(tmp_path)
    assert list(table.columns) == list(pd.read_csv(ROOT / "configs/final_test_models.csv").columns)
    assert sorted(table.dataset) == sorted(chosen.dataset)
    assert all((tmp_path / f).is_file() for f in table.model_file)
    first = (tmp_path / "configs/final_test_models.csv").read_bytes()
    (tmp_path / "models/index.csv").write_text("broken")
    freeze_final_models(tmp_path)
    assert (tmp_path / "configs/final_test_models.csv").read_bytes() == first
