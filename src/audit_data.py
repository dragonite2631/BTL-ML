"""Validate UCI tables and remove exact redundant rows before splitting."""

from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from math import isfinite, pi, sqrt
from pathlib import Path

LABELS = {
    "rice": ("Cammeo", "Osmancik"),
    "dry_bean": ("BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"),
    "raisin": ("Besni", "Kecimen"),
}
RAISIN_SOURCE = "https://dergipark.org.tr/en/download/article-file/1227592#page=4"
RAISIN_DESCRIPTION = {
    "Area": "Số pixel trong biên của hạt.",
    "Perimeter": "Độ dài đường biên của hạt.",
    "MajorAxisLength": "Độ dài trục lớn của ellipse tương đương.",
    "MinorAxisLength": "Độ dài trục nhỏ của ellipse tương đương.",
    "Eccentricity": "Độ lệch tâm của ellipse tương đương.",
    "ConvexArea": "Số pixel trong bao lồi của hạt.",
    "Extent": "Tỷ số diện tích hạt trên diện tích hộp giới hạn.",
}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def _write_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _parse_features(row, variables, row_id):
    values = []
    for value, column in zip(row, variables, strict=True):
        try:
            number = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"row_id={row_id}, {column['name']}: giá trị số sai hoặc thiếu.") from exc
        if not number.is_finite() or not isfinite(float(number)):
            raise ValueError(f"row_id={row_id}, {column['name']}: không hữu hạn.")
        if column["type"] == "Integer" and number != number.to_integral_value():
            raise ValueError(f"row_id={row_id}, {column['name']}: cần số nguyên.")
        values.append(number)
    return tuple(values)


def _check_domain(features, values, row_id):
    by_name = {name.lower().replace("_", ""): value for name, value in zip(features, values, strict=True)}
    for key in ("area", "convexarea", "perimeter", "majoraxislength", "minoraxislength", "equivdiameter"):
        if key in by_name and by_name[key] <= 0:
            raise ValueError(f"row_id={row_id}, {key}: cần độ dài hoặc diện tích dương.")
    for key in ("eccentricity", "extent", "solidity"):
        if key in by_name and not 0 <= by_name[key] <= 1:
            raise ValueError(f"row_id={row_id}, {key}: ngoài [0, 1].")
    for outer, inner in (("majoraxislength", "minoraxislength"), ("convexarea", "area")):
        if outer in by_name and inner in by_name and by_name[outer] < by_name[inner]:
            raise ValueError(f"row_id={row_id}: {outer} nhỏ hơn {inner}.")

    if "aspectratio" in by_name:
        area = float(by_name["area"])
        major = float(by_name["majoraxislength"])
        perimeter = float(by_name["perimeter"])
        diameter = float(by_name["equivdiameter"])
        derived = {
            "aspectratio": major / float(by_name["minoraxislength"]),
            "solidity": area / float(by_name["convexarea"]),
            "equivdiameter": sqrt(4 * area / pi),
            "roundness": 4 * pi * area / perimeter**2,
            "compactness": diameter / major,
        }
        # The source stores equivalent diameter to about seven decimal places.
        # The common absolute tolerance also covers input and result rounding.
        for key, expected in derived.items():
            if abs(float(by_name[key]) - expected) > 1e-7:
                raise ValueError(f"row_id={row_id}, {key}: lệch công thức quá 1e-7.")


def _read_clean(path, metadata, dataset):
    variables = [variable for variable in metadata["variables"] if variable["role"] == "Feature"]
    features = [variable["name"] for variable in variables]
    labels = {name: code for code, name in enumerate(LABELS[dataset])}
    raw_counts, removed_counts = Counter(), Counter()
    kept, removed = [], []
    by_exact, by_float = {}, {}

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or header != features + ["Class"]:
            raise ValueError(f"{dataset}: header khác schema UCI.")
        if len(features) != metadata["num_features"]:
            raise ValueError(f"{dataset}: số đặc trưng khác metadata.")

        for row_id, row in enumerate(reader):
            if len(row) != len(header):
                raise ValueError(f"row_id={row_id}: số trường sai.")
            name = row[-1].strip()
            if name not in labels:
                raise ValueError(f"row_id={row_id}: nhãn ngoài tập lớp UCI.")
            values = _parse_features(row[:-1], variables, row_id)
            _check_domain(features, values, row_id)
            raw_counts[name] += 1

            if values in by_exact:
                kept_id, kept_label = by_exact[values]
                if kept_label != name:
                    raise ValueError(f"row_id={kept_id} và {row_id}: cùng đặc trưng khác nhãn.")
                removed_counts[name] += 1
                removed.append((dataset, row_id, kept_id, name, "exact_same_label"))
                continue

            as_float = tuple(float(value) for value in values)
            if as_float in by_float:
                raise ValueError(f"row_id={by_float[as_float]} và {row_id}: độ chính xác float64 làm trùng hai dòng khác nhau.")
            by_float[as_float] = row_id
            by_exact[values] = (row_id, name)
            kept.append((row_id, *values, labels[name]))

    if raw_counts.keys() != labels.keys() or raw_counts.total() != metadata["num_instances"]:
        raise ValueError(f"{dataset}: số dòng hoặc tập lớp khác metadata.")
    if dataset == "raisin" and set(raw_counts.values()) != {450}:
        raise ValueError("raisin: số dòng mỗi lớp khác metadata.")
    counts = [(dataset, name, label, raw_counts[name], removed_counts[name],
               raw_counts[name] - removed_counts[name]) for name, label in labels.items()]
    if sum(row[-1] for row in counts) != len(kept) or any(row[-1] < 1 for row in counts):
        raise ValueError(f"{dataset}: dòng sạch không đối soát được.")
    return features, labels, counts, kept, removed


def audit_dataset(dataset: str, root: Path) -> dict:
    raw_dir = root / "data" / "raw" / dataset
    metadata_dir = root / "reports/metadata/sources" / dataset
    manifest = json.loads((metadata_dir / "manifest.json").read_text(encoding="utf-8"))
    data_path, metadata_path = raw_dir / "data.csv", metadata_dir / "metadata.json"
    if _digest(data_path) != manifest["sha256"] or _digest(metadata_path) != manifest["metadata_sha256"]:
        raise ValueError(f"{dataset}: SHA-256 nguồn hoặc metadata khác manifest.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))["data"]
    features, labels, counts, kept, removed = _read_clean(data_path, metadata, dataset)
    processed = root / "data" / "processed"
    clean_path, labels_path = processed / f"{dataset}.csv", root / "reports/metadata/labels" / f"{dataset}_labels.json"
    _write_csv(clean_path, ["row_id", *features, "label"], kept)
    _write_json(labels_path, {str(code): name for name, code in labels.items()})
    actual = list(csv.reader(clean_path.read_text(encoding="utf-8").splitlines()))
    expected = [list(map(str, row)) for row in kept]
    if actual[1:] != expected:
        raise ValueError(f"{dataset}: khác biệt khi đọc lại bản sạch.")

    _write_csv(processed / f"{dataset}_cleaning_log.csv",
               ["dataset", "removed_row_id", "kept_row_id", "label", "reason"], removed)
    report = root / "reports" / "tables" / "data_audit"
    _write_csv(report / f"{dataset}_meta.csv", ["dataset", "label", "encoded_label", "raw", "removed", "clean"], counts)
    _write_csv(report / f"{dataset}_dictionary.csv",
               ["dataset", "column", "role", "type", "unit", "description", "source"],
               [(dataset, variable["name"], variable["role"], variable["type"], variable.get("units", ""),
                 RAISIN_DESCRIPTION.get(variable["name"], variable.get("description", ""))
                 if dataset == "raisin" else variable.get("description", ""),
                 RAISIN_SOURCE if dataset == "raisin" and variable["name"] in RAISIN_DESCRIPTION else manifest["metadata_url"])
                for variable in metadata["variables"]])
    result = {
        "dataset": dataset, "raw": len(kept) + len(removed), "removed": len(removed),
        "clean": len(kept), "features": features, "n_features": len(features),
        "source_sha256": manifest["sha256"], "sha256": _digest(clean_path), "labels_sha256": _digest(labels_path),
        "fingerprint": "decimal_exact_before_float64",
        "group_id_present": False,
    }
    _write_json(root / "reports" / "logs" / "data_audit" / f"{dataset}.json", result)
    return result
