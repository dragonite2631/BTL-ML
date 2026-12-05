"""Fetch and verify the official UCI source files used by the audit."""

import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
UCI = "https://archive.ics.uci.edu"
DATASETS = {
    "rice": (545, "rice%2Bcammeo%2Band%2Bosmancik.zip"),
    "dry_bean": (602, "dry%2Bbean%2Bdataset.zip"),
    "raisin": (850, "raisin.zip"),
}

_ATTRIBUTE = re.compile(r"""^@attribute\s+(?:"([^"]+)"|'([^']+)'|([^\s]+))\s+""", re.IGNORECASE)


def _read_url(url):
    request = Request(url, headers={"User-Agent": "BTL-ML-reproducible-source/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def _hash(payload):
    return hashlib.sha256(payload).hexdigest()


def _verified_manifest(folder, metadata_dir, dataset, uci_id):
    manifest = json.loads((metadata_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset"] != dataset or manifest["uci_id"] != uci_id:
        raise ValueError(f"{folder}: manifest không đúng bộ dữ liệu.")
    files = {folder / "data.csv": "sha256", metadata_dir / "metadata.json": "metadata_sha256"}
    if manifest["source_format"] == "zip/arff":
        files[folder / "source.zip"] = "archive_sha256"
    for path, sha_key in files.items():
        if _hash(path.read_bytes()) != manifest[sha_key]:
            raise ValueError(f"{path}: SHA-256 khác manifest.")
    return manifest


def _arff_member(payload, depth=0):
    """Read a single ARFF member without unpacking the archive onto disk."""
    with ZipFile(BytesIO(payload)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".arff")]
        if len(members) == 1:
            return members[0], archive.read(members[0])
        nested = [name for name in archive.namelist() if name.lower().endswith(".zip")]
        if not members and len(nested) == 1 and depth < 2:
            name, content = _arff_member(archive.read(nested[0]), depth + 1)
            return f"{nested[0]}!{name}", content
    raise ValueError("Gói UCI cần có đúng một tệp ARFF để xác định nguồn.")


def _arff_csv(payload):
    columns = []
    body = []
    in_data = False
    for line in payload.decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if in_data:
            body.append(line)
        elif line.lower() == "@data":
            in_data = True
        elif line.lower().startswith("@attribute"):
            match = _ATTRIBUTE.match(line)
            if match is None:
                raise ValueError(f"Khai báo cột ARFF không hợp lệ: {line}")
            columns.append(next(value for value in match.groups() if value is not None))
    if not columns or not body:
        raise ValueError("Thiếu header hoặc bản ghi trong ARFF UCI.")
    output = StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerow(columns)
    output.write("\n".join(body))
    output.write("\n")
    return output.getvalue().encode("utf-8")


def fetch_source(dataset, root=ROOT):
    """Return the source manifest, verifying already downloaded bytes first."""
    uci_id, archive_name = DATASETS[dataset]
    folder = Path(root) / "data" / "raw" / dataset
    metadata_dir = Path(root) / "reports/metadata/sources" / dataset
    if (metadata_dir / "manifest.json").is_file() and (folder / "data.csv").is_file():
        return _verified_manifest(folder, metadata_dir, dataset, uci_id)

    metadata_url = f"{UCI}/api/dataset?id={uci_id}"
    metadata = _read_url(metadata_url)
    details = json.loads(metadata)["data"]
    if details["uci_id"] != uci_id:
        raise ValueError(f"UCI trả sai ID cho {dataset}: {details['uci_id']}")
    url = details["data_url"]
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname != "archive.ics.uci.edu":
        raise ValueError(f"URL CSV không thuộc kho UCI: {url}")

    archive = None
    archive_info = {}
    try:
        data = _read_url(url)
        source_format = "csv"
    except (URLError, TimeoutError) as error:
        url = f"{UCI}/static/public/{uci_id}/{archive_name}"
        archive = _read_url(url)
        member, arff = _arff_member(archive)
        data = _arff_csv(arff)
        source_format = "zip/arff"
        archive_info = {"archive_sha256": _hash(archive), "member": member, "csv_download_error": str(error)}
    manifest = {
        "dataset": dataset,
        "uci_id": uci_id,
        "url": url,
        "metadata_url": metadata_url,
        "doi": details["dataset_doi"],
        "license": "CC BY 4.0",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_format": source_format,
        "data_bytes": len(data),
        "sha256": _hash(data),
        "metadata_sha256": _hash(metadata),
        **archive_info,
    }
    previous = metadata_dir / "manifest.json"
    if previous.is_file():
        expected = json.loads(previous.read_text(encoding="utf-8"))
        if expected["sha256"] != manifest["sha256"]:
            raise ValueError(f"{dataset}: SHA-256 của CSV mới khác bản nguồn đã ghi.")
    folder.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "metadata.json").write_bytes(metadata)
    (folder / "data.csv").write_bytes(data)
    if archive is not None:
        (folder / "source.zip").write_bytes(archive)
    temporary = metadata_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_dir / "manifest.json")
    return _verified_manifest(folder, metadata_dir, dataset, uci_id)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="rice, dry_bean, raisin hoặc all")
    parser.add_argument("--root", type=Path, default=ROOT, help="Thư mục dự án đích")
    args = parser.parse_args()
    unknown = set(args.datasets).difference(DATASETS, {"all"})
    if unknown:
        parser.error("Bộ dữ liệu không hợp lệ: " + ", ".join(sorted(unknown)))
    selected = DATASETS if not args.datasets or "all" in args.datasets else dict.fromkeys(args.datasets)
    for key in selected:
        result = fetch_source(key, args.root)
        print(f"{key}: {result['source_format']} | {result['data_bytes']:,} bytes | SHA-256 {result['sha256']}")
