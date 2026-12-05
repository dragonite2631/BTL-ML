"""Generate, validate, and publish fixed train/validation/test partitions and train-only CV5."""

import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as splitter_version
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.source import DATASETS, ROOT


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _json(contents):
    return (json.dumps(contents, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def split_digest(manifest):
    return sha256(_json({key: value for key, value in manifest.items() if key != "split_id"}))


def save(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(contents)
    temporary.replace(path)


def table(payload):
    return pd.read_csv(BytesIO(payload))


def verified_bytes(path, digest):
    payload = path.read_bytes()
    if sha256(payload) != digest:
        raise ValueError(f"{path}: SHA-256 khác manifest.")
    return payload


def _counts(frame, codes):
    counts = frame["label"].value_counts()
    if set(counts.index) != set(codes):
        raise ValueError("Tập chia thiếu lớp hoặc có nhãn ngoài bảng mã.")
    return {"total": len(frame), "by_class": {str(code): int(counts[code]) for code in codes}}


def _delta(left, right):
    return max(
        100 * abs(left["by_class"][key] / left["total"] - count / right["total"])
        for key, count in right["by_class"].items()
    )


def _ids(frame):
    return frame["row_id"].tolist()


def _csv(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def split_dataset(dataset: str, root: Path = ROOT) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"Bộ dữ liệu lạ: {dataset}")
    root = Path(root)
    data = root / "data"
    manifest_dir = root / "reports/metadata/splits"

    audit_path = root / "reports" / "logs" / "data_audit" / f"{dataset}.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    frame = table(verified_bytes(data / "processed" / f"{dataset}.csv", audit["sha256"]))
    labels = json.loads(verified_bytes(root / "reports/metadata/labels" / f"{dataset}_labels.json", audit["labels_sha256"]))
    codes = list(range(len(labels)))
    if set(labels) != {str(code) for code in codes} or frame.columns[0] != "row_id" or frame.columns[-1] != "label":
        raise ValueError("Schema bộ sạch hoặc bảng mã nhãn không hợp lệ.")
    features = frame.columns[1:-1].tolist()
    if not features or not frame["row_id"].is_unique or not np.isfinite(frame[features].to_numpy(dtype=float)).all():
        raise ValueError("ID hoặc đặc trưng bộ sạch không hợp lệ.")
    if frame.duplicated(subset=features).any():
        raise ValueError("Bộ sạch còn vector đặc trưng trùng.")

    pool_pos, test_pos = train_test_split(np.arange(len(frame)), test_size=0.20,
                                          stratify=frame["label"], random_state=42)
    pool = frame.iloc[sorted(pool_pos)].reset_index(drop=True)
    tr, va = train_test_split(np.arange(len(pool)), test_size=0.20, stratify=pool["label"], random_state=42)
    partitions = {"train": pool.iloc[sorted(tr)].reset_index(drop=True),
                  "val": pool.iloc[sorted(va)].reset_index(drop=True),
                  "test": frame.iloc[sorted(test_pos)].reset_index(drop=True)}
    train = partitions["train"]
    row_sets = [set(_ids(part)) for part in partitions.values()]
    vectors = [set(part[features].itertuples(index=False, name=None)) for part in partitions.values()]
    overlaps = [len(a & b) for groups in (row_sets, vectors) for i, a in enumerate(groups) for b in groups[i+1:]]
    if any(overlaps) or set.union(*row_sets) != set(_ids(frame)):
        raise ValueError("Train, val, test giao nhau hoặc thiếu mẫu.")
    counts = {key: _counts(part, codes) for key, part in {"clean": frame, **partitions}.items()}
    deltas = [_delta(counts[key], counts["clean"]) for key in partitions]
    folds, seen = [], []
    for fit, valid in StratifiedKFold(5, shuffle=True, random_state=42).split(train, train.label):
        fit_ids, valid_ids = _ids(train.iloc[fit]), _ids(train.iloc[valid])
        if set(fit_ids) & set(valid_ids) or set(fit_ids) | set(valid_ids) != row_sets[0]:
            raise ValueError("Fold phải chia hết và chỉ dùng tập train.")
        folds.append({"train_row_ids": fit_ids, "validation_row_ids": valid_ids})
        seen.extend(valid_ids)
    if sorted(seen) != sorted(row_sets[0]):
        raise ValueError("Mỗi mẫu train phải xuất hiện đúng một lần ở validation fold.")
    cv = _json({"dataset": dataset, "folds": folds})
    payloads = {name: _csv(part) for name, part in partitions.items()}
    reference = root / "configs/test_reference.csv"
    if reference.exists():
        expected_test_hash = pd.read_csv(reference).set_index("dataset").at[dataset, "test_sha256"]
        if sha256(payloads["test"]) != expected_test_hash:
            raise ValueError("Các mẫu test khác bộ test đã khóa.")
    manifest = {"dataset": dataset, "schema_version": 2, "splitter_version": splitter_version,
                "split_seed": 42, "cv_seed": 42, "n_splits": 5, "cv_population": "train",
                "fractions": {"train": .64, "val": .16, "test": .20},
                "processed_sha256": audit["sha256"], "labels_sha256": audit["labels_sha256"],
                "cv_sha256": sha256(cv), "feature_columns": features, "counts": counts,
                "checks": {"row_overlap": 0, "feature_overlap": 0, "max_class_ratio_delta_pp": max(deltas)}}
    for name, part in partitions.items():
        manifest[f"{name}_sha256"] = sha256(payloads[name])
        manifest[f"{name}_row_ids"] = _ids(part)
        pd.testing.assert_frame_equal(table(payloads[name]), part)
    manifest["split_id"] = split_digest(manifest)
    manifest_file = manifest_dir / f"{dataset}_split.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Bộ chia hiện tại khác bản đã lưu. Kiểm tra dữ liệu và phiên bản thư viện.")
    for name, payload in payloads.items():
        path = data / "splits" / name / f"{dataset}.csv"
        if path.is_file():
            verified_bytes(path, manifest[f"{name}_sha256"])
        else:
            save(path, payload)
    save(manifest_dir / f"{dataset}_cv5.json", cv)
    save(manifest_file, _json(manifest))
    return manifest
