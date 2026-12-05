from io import BytesIO
import json
from urllib.error import URLError
from zipfile import ZipFile

import pytest

from src import source


def test_cached_uci_bytes_are_verified_before_reuse(tmp_path, monkeypatch):
    url = "https://archive.ics.uci.edu/static/public/545/data.csv"
    metadata = json.dumps({"data": {"uci_id": 545, "data_url": url, "dataset_doi": "example"}}).encode()
    payload = b"Area,Class\n101,Cammeo\n"
    responses = iter([metadata, payload])
    monkeypatch.setattr(source, "_read_url", lambda _: next(responses))

    first = source.fetch_source("rice", tmp_path)
    assert not list((tmp_path / "data").rglob("*.json"))
    assert first == source.fetch_source("rice", tmp_path)
    path = tmp_path / "data" / "raw" / "rice" / "data.csv"
    assert path.read_bytes() == payload

    path.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        source.fetch_source("rice", tmp_path)


def test_redownload_matches_saved_source_before_publication(tmp_path, monkeypatch):
    metadata = json.dumps({"data": {"uci_id": 545, "data_url": "https://archive.ics.uci.edu/data.csv",
                                    "dataset_doi": "example"}}).encode()
    payload = b"Area,Class\n101,Cammeo\n"
    responses = iter([metadata, payload, metadata, payload + b"102,Osmancik\n", metadata, payload])
    monkeypatch.setattr(source, "_read_url", lambda _: next(responses))
    manifest = source.fetch_source("rice", tmp_path)
    raw = tmp_path / "data/raw/rice/data.csv"
    raw.unlink()
    with pytest.raises(ValueError, match="SHA-256"):
        source.fetch_source("rice", tmp_path)
    assert not raw.exists()
    assert source.fetch_source("rice", tmp_path)["sha256"] == manifest["sha256"]


def test_archive_fallback_keeps_exact_arff_values(tmp_path, monkeypatch):
    url = "https://archive.ics.uci.edu/static/public/850/data.csv"
    metadata = json.dumps({"data": {"uci_id": 850, "data_url": url, "dataset_doi": "example"}}).encode()
    archive = BytesIO()
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("dataset.arff", "@attribute Area real\n@attribute Class {Besni,Kecimen}\n@data\n1.234567890123456789,Besni\n")

    def read(endpoint):
        if "/api/" in endpoint:
            return metadata
        if endpoint == url:
            raise URLError("CSV unavailable")
        return archive.getvalue()

    monkeypatch.setattr(source, "_read_url", read)
    manifest = source.fetch_source("raisin", tmp_path)
    folder = tmp_path / "data" / "raw" / "raisin"
    assert manifest["member"] == "dataset.arff"
    assert (folder / "source.zip").read_bytes() == archive.getvalue()
    assert (folder / "data.csv").read_bytes() == b"Area,Class\n1.234567890123456789,Besni\n"
