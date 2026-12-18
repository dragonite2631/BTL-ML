"""Read previously verified partitions. Test access is explicit and guarded."""

import json
import os
from pathlib import Path

import numpy as np

from src.source import DATASETS, ROOT
from src.splits import split_digest, table, verified_bytes


def _manifest(dataset, root):
    if dataset not in DATASETS:
        raise ValueError(f"Bộ dữ liệu lạ: {dataset}")
    manifest = json.loads((root / "reports/metadata/splits" / f"{dataset}_split.json").read_text(encoding="utf-8"))
    if manifest.get("split_id") != split_digest(manifest):
        raise ValueError(f"{dataset}: nội dung manifest không khớp split_id.")
    return manifest


def _partition(dataset, root, portion):
    root = Path(root)
    manifest = _manifest(dataset, root)
    frame = table(verified_bytes(root / "data" / "splits" / portion / f"{dataset}.csv", manifest[f"{portion}_sha256"]))
    features = manifest["feature_columns"]
    if frame.columns.tolist() != ["row_id", *features, "label"] or frame["row_id"].tolist() != manifest[f"{portion}_row_ids"]:
        raise ValueError(f"{dataset}: schema hoặc row_id của {portion} không khớp manifest.")
    labels = json.loads(verified_bytes(root / "reports/metadata/labels" / f"{dataset}_labels.json", manifest["labels_sha256"]))
    return frame[features], frame["label"].to_numpy(), frame["row_id"].to_numpy(), labels


def load_train(dataset, root=ROOT):
    return _partition(dataset, root, "train")


def load_val(dataset, root=ROOT):
    return _partition(dataset, root, "val")


def approved_split_id(dataset, root=ROOT):
    root = Path(root)
    if not (root / "reports/metadata/splits" / f"{dataset}_split.json").is_file():
        raise PermissionError("G2: cần tạo và kiểm tra bộ chia ở bước 4.")
    return _manifest(dataset, root)["split_id"]


def load_test(dataset, root=ROOT, flag="FINAL_EVAL"):
    # Round 2 opens test under its own flag so that rerunning round 1 cannot trigger it.
    if os.environ.get(flag) != "1":
        raise PermissionError("Test khóa. Chỉ mở trong phiên đánh giá cuối đã được duyệt.")
    return _partition(dataset, root, "test")


def load_folds(dataset, root=ROOT):
    root = Path(root)
    manifest = _manifest(dataset, root)
    cv_path = root / "reports/metadata/splits" / f"{dataset}_cv5.json"
    contents = json.loads(verified_bytes(cv_path, manifest["cv_sha256"]))
    _, _, row_ids, _ = load_train(dataset, root)
    positions = {row_id: index for index, row_id in enumerate(row_ids)}
    folds = [
        (np.array([positions[i] for i in fold["train_row_ids"]], dtype=int),
         np.array([positions[i] for i in fold["validation_row_ids"]], dtype=int))
        for fold in contents["folds"]
    ]
    if len(folds) != manifest["n_splits"]:
        raise ValueError("Số fold khác manifest.")
    return folds
