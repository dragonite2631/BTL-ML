import json

import numpy as np
import pandas as pd
import pytest

from src.splits import sha256


@pytest.fixture
def sample_project(tmp_path):
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    frame = pd.DataFrame({"row_id": 2 * np.arange(200), "Area": np.arange(200) + 1,
                          "Perimeter": np.arange(200) + 2.5, "label": np.arange(200) % 2})
    frame_path = processed / "rice.csv"
    frame.to_csv(frame_path, index=False)
    label_path = tmp_path / "reports/metadata/labels/rice_labels.json"
    label_path.parent.mkdir(parents=True)
    label_path.write_text('{"0":"Cammeo","1":"Osmancik"}', encoding="utf-8")
    report = tmp_path / "reports" / "logs" / "data_audit"
    report.mkdir(parents=True)
    (report / "rice.json").write_text(
        json.dumps({"sha256": sha256(frame_path.read_bytes()),
                    "labels_sha256": sha256(label_path.read_bytes())}), encoding="utf-8")
    return tmp_path
