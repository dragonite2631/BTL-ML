from pathlib import Path

import matplotlib
import pytest

from src.eda import run_eda
from src.splits import split_dataset

matplotlib.use("Agg")


def test_real_eda_is_guarded_until_g2(tmp_path):
    with pytest.raises(PermissionError, match="G2"):
        run_eda("rice", tmp_path)


def test_eda_exports_summary_and_figures_using_only_train(sample_project: Path):
    split_dataset("rice", sample_project)
    (sample_project / "data/splits/val/rice.csv").unlink()
    (sample_project / "data" / "splits" / "test" / "rice.csv").unlink()

    classes, stats, pairs, vif, figures, findings = run_eda("rice", sample_project)
    assert classes["n"].sum() == 128
    assert stats["count"].eq(128).all()
    assert len(pairs) == 1 and abs(pairs.iloc[0]["pearson_r"] - 1) < 1e-10
    assert set(vif["feature"]) == {"Area", "Perimeter"}
    assert len(figures) == 3 and all(figure.stat().st_size > 0 for figure in figures)
    assert "128" in findings
    assert not (sample_project / "data" / "splits" / "test" / "rice.csv").exists()
