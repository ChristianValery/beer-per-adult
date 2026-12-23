"""Download tests, with a fake fetcher instead of the network."""

import hashlib
import json
from pathlib import Path

import pytest

from beer_per_adult.download import (
    ACCESS_NAMES,
    CSV_NAME,
    DATASETS,
    METADATA_NAME,
    WHO_SOURCES_NAME,
    WHO_VALUES_NAME,
    download,
)

FILES = {
    CSV_NAME: b"Entity,Code,Year\r\n",
    METADATA_NAME: b'{"columns": {"beer": {"lastUpdated": "2026-05-22"}}}',
    WHO_VALUES_NAME: b'{"value": [{"Date": "2026-07-06T09:45:17"}, {"Date": "2018-05-11T00:00"}]}',
    WHO_SOURCES_NAME: b'{"value": []}',
}
CONTENT = {url: FILES[name] for urls in DATASETS.values() for name, url in urls.items()}


@pytest.mark.parametrize(
    ("dataset", "updates"),
    [("owid", ["2026-05-22"]), ("who", ["2018-05-11", "2026-07-06"])],
)
def test_files_are_saved_unchanged_with_access_record(
    tmp_path: Path, dataset: str, updates: list[str]
) -> None:
    download(dataset, tmp_path, fetcher=CONTENT.__getitem__)
    record = json.loads((tmp_path / ACCESS_NAMES[dataset]).read_text())
    assert record["source_last_updated"] == updates
    assert record["accessed_at_utc"]
    for name in DATASETS[dataset]:
        assert (tmp_path / name).read_bytes() == FILES[name]
        assert record["files"][name]["sha256"] == hashlib.sha256(FILES[name]).hexdigest()


def test_existing_file_is_only_replaced_with_force(tmp_path: Path) -> None:
    download("owid", tmp_path, fetcher=CONTENT.__getitem__)
    path = tmp_path / CSV_NAME
    path.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        download("owid", tmp_path, fetcher=CONTENT.__getitem__)
    assert path.read_bytes() == b"old"
    download("owid", tmp_path, force=True, fetcher=CONTENT.__getitem__)
    assert path.read_bytes() == FILES[CSV_NAME]


def test_failed_download_leaves_no_file(tmp_path: Path) -> None:
    only_csv = {DATASETS["owid"][CSV_NAME]: b"x"}
    with pytest.raises(KeyError):
        download("owid", tmp_path, fetcher=only_csv.__getitem__)
    assert not list(tmp_path.iterdir())
