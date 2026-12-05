from pathlib import Path

import pytest

from src.audit_data import _read_clean

META = {"variables": [{"name": "Area", "role": "Feature", "type": "Integer"}],
        "num_features": 1, "num_instances": 4}


def write(tmp_path: Path, data: str):
    path = tmp_path / "data.csv"
    path.write_text(data, encoding="utf-8")
    return path


def test_exact_numeric_duplicates_keep_first_id(tmp_path):
    path = write(tmp_path, "Area,Class\n1,Cammeo\n1.0,Cammeo\n2,Cammeo\n3,Osmancik\n")
    _, _, _, clean, removed = _read_clean(path, META, "rice")
    assert [row[0] for row in clean] == [0, 2, 3]
    assert removed[0][1:3] == (1, 0)


@pytest.mark.parametrize(("data", "message"), [
    ("Area,Class\n1,Cammeo\n1.0,Osmancik\n", "khác nhãn"),
    ("Area,Class\n-1,Cammeo\n", "dương"),
    ("Area,Class\nNaN,Cammeo\n", "không hữu hạn"),
    ("Area,Class\n1,new-label\n", "ngoài tập"),
    ("Area,Area,Class\n1,1,Cammeo\n", "header"),
])
def test_invalid_source_is_blocked(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        _read_clean(write(tmp_path, data), META, "rice")


def test_dry_bean_inconsistent_derived_value_is_blocked():
    from decimal import Decimal

    from src.audit_data import _check_domain

    columns = ["Area", "MajorAxisLength", "MinorAxisLength", "Perimeter", "ConvexArea",
               "AspectRatio", "Solidity", "EquivDiameter", "Roundness", "Compactness"]
    values = tuple(map(Decimal, ("100", "20", "10", "40", "100", "3", "1", "11.28379167", "0.785398163", "0.564189584")))
    with pytest.raises(ValueError, match="aspectratio.*1e-7"):
        _check_domain(columns, values, 0)

