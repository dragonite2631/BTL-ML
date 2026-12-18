"""Predict only with the three frozen CV winners. Replay the saved test predictions on later runs."""

from io import BytesIO
import json
import os

import joblib
import numpy as np
import pandas as pd

from src.data import approved_split_id, load_test
from src.source import DATASETS, ROOT
from src.splits import save, sha256, verified_bytes


def freeze_final_models(root=ROOT):
    """Copy each dataset's CV5 winner to models/final_*.pkl and record it before test is opened.

    Never overwrites: once configs/final_test_models.csv exists the selection is frozen.
    """
    path = root / "configs/final_test_models.csv"
    if path.exists():
        return pd.read_csv(path)
    registry = pd.read_csv(root / "models/index.csv")
    winners = registry[registry.selected_by_train_cv.astype(bool)].set_index("dataset")
    if not winners.index.is_unique or set(winners.index) != set(DATASETS):
        raise ValueError("models/index.csv phải có đúng một mô hình được chọn cho mỗi bộ.")
    rows = []
    for ds, w in winners.iterrows():
        blob = verified_bytes(root / w.file, w.sha256)
        manifest = json.loads((root / f"reports/metadata/splits/{ds}_split.json").read_text(encoding="utf-8"))
        target = f"models/final_{ds}_{w.model}_{w.sha256[:12]}.pkl"
        save(root / target, blob)
        rows.append(dict(dataset=ds, model=w.model, train_cv_macro_f1=w.train_cv_macro_f1, train_rows=w.train_rows,
                         split_id=w.split_id, model_file=target, model_sha256=w.sha256,
                         test_sha256=manifest["test_sha256"]))
    table = pd.DataFrame(rows)
    save(path, table.to_csv(index=False, lineterminator="\n").encode())
    return table


def final_predictions(root=ROOT):
    freeze_final_models(root)
    selection = (root / "configs/final_test_models.csv").read_bytes()
    winners = pd.read_csv(BytesIO(selection)).set_index("dataset")
    if not winners.index.is_unique or set(winners.index) != set(DATASETS):
        raise ValueError("Danh sách chốt phải có đúng một mô hình cho mỗi bộ.")

    receipt_path = root / "reports/metadata/final_test_run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if receipt is not None and receipt["selection_sha256"] != sha256(selection):
        raise ValueError("Danh sách chốt đã thay đổi sau khi chấm test.")
    if receipt is None and os.environ.get("FINAL_EVAL") != "1":
        raise PermissionError("Lần dự đoán test đầu tiên cần FINAL_EVAL=1.")

    predictions, digests = {}, {}
    for ds, winner in winners.iterrows():
        if approved_split_id(ds, root) != winner.split_id:
            raise ValueError(f"{ds}: bộ chia khác bản đã chốt.")
        manifest = json.loads((root / f"reports/metadata/splits/{ds}_split.json").read_text(encoding="utf-8"))
        if manifest["test_sha256"] != winner.test_sha256:
            raise ValueError(f"{ds}: mã băm test khác bản đã chốt.")
        path = root / f"reports/predictions/test/{ds}.csv"
        if receipt is None:
            model = joblib.load(BytesIO(verified_bytes(root / winner.model_file, winner.model_sha256)))
            X, y, ids, labels = load_test(ds, root)
            pred = model.predict(X)
            codes = sorted(map(int, labels))
            if not np.isin(pred, codes).all() or len(pred) != len(ids):
                raise ValueError(f"{ds}: dự đoán thiếu mẫu hoặc chứa nhãn lạ.")
            frame = pd.DataFrame({"row_id": ids, "true_label": [labels[str(i)] for i in y],
                                  "pred_label": [labels[str(i)] for i in pred],
                                  "Area": X["Area"].to_numpy(), "Perimeter": X["Perimeter"].to_numpy()})
            blob = frame.to_csv(index=False, lineterminator="\n").encode()
            save(path, blob)
            digests[ds] = sha256(blob)
        else:
            blob = verified_bytes(path, receipt["prediction_sha256"][ds])
        frame = pd.read_csv(BytesIO(blob))
        if not frame.row_id.is_unique or frame.row_id.tolist() != manifest["test_row_ids"]:
            raise ValueError(f"{ds}: ID dự đoán khác danh sách mẫu test.")
        predictions[ds] = frame

    if receipt is None:
        record = {"selection_sha256": sha256(selection), "prediction_sha256": digests}
        save(receipt_path, (json.dumps(record, indent=2) + "\n").encode())
    return winners, predictions
