"""Download tests, with a fake fetcher instead of the network."""

import hashlib
import json
from pathlib import Path

import pytest

from beer_per_adult.download import ACCESS_NAME, CSV_URL, METADATA_NAME, METADATA_URL, download

CONTENT = {
    CSV_URL: b"Entity,Code,Year\r\n",
    METADATA_URL: b'{"columns": {"beer": {"lastUpdated": "2026-05-22"}}}',
}


def test_files_are_saved_unchanged_with_access_record(tmp_path: Path) -> None:
    path = download(tmp_path, fetcher=CONTENT.__getitem__)
    record = json.loads((tmp_path / ACCESS_NAME).read_text())
    assert path.read_bytes() == CONTENT[CSV_URL]
    assert (tmp_path / METADATA_NAME).read_bytes() == CONTENT[METADATA_URL]
    assert record["csv_sha256"] == hashlib.sha256(CONTENT[CSV_URL]).hexdigest()
    assert record["source_last_updated"] == ["2026-05-22"]
    assert record["accessed_at_utc"]


def test_existing_file_is_only_replaced_with_force(tmp_path: Path) -> None:
    path = download(tmp_path, fetcher=CONTENT.__getitem__)
    path.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        download(tmp_path, fetcher=CONTENT.__getitem__)
    assert path.read_bytes() == b"old"
    download(tmp_path, force=True, fetcher=CONTENT.__getitem__)
    assert path.read_bytes() == CONTENT[CSV_URL]


def test_failed_download_leaves_no_file(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        download(tmp_path, fetcher={CSV_URL: b"x"}.__getitem__)
    assert not list(tmp_path.iterdir())
