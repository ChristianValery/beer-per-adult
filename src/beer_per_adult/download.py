"""Download the raw data and record when and from where it was obtained.

Two datasets are saved, each with its own access record:
- ``owid``: the values analysed in this project (WHO data, distributed by Our World in Data);
- ``who``: the same indicator from the WHO API, used only for its description of the
  sources and to measure the effect of later revisions.

Usage: python -m beer_per_adult.download [--dataset {owid,who}] [--force]
"""

import argparse
import hashlib
import json
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

OWID_URL = "https://ourworldindata.org/grapher/beer-consumption-per-person"
OWID_QUERY = "?v=1&csvType=full&useColumnShortNames=false"
CSV_NAME = "beer-consumption-per-person.csv"
METADATA_NAME = "beer-consumption-per-person.metadata.json"

WHO_URL = "https://ghoapi.azureedge.net/api"
WHO_FILTER = quote("Dim1 eq 'ALCOHOLTYPE_SA_BEER'")
WHO_SOURCE_FILTER = quote("startswith(Code,'DATASOURCE_GISAH')")
WHO_VALUES_NAME = "who-beer-values.json"
WHO_SOURCES_NAME = "who-beer-sources.json"

# Dataset -> file name -> URL.
DATASETS = {
    "owid": {
        CSV_NAME: f"{OWID_URL}.csv{OWID_QUERY}",
        METADATA_NAME: f"{OWID_URL}.metadata.json{OWID_QUERY}",
    },
    "who": {
        WHO_VALUES_NAME: f"{WHO_URL}/SA_0000001400?$filter={WHO_FILTER}",
        WHO_SOURCES_NAME: (
            f"{WHO_URL}/DIMENSION/DATASOURCE/DimensionValues?$filter={WHO_SOURCE_FILTER}"
        ),
    },
}
ACCESS_NAMES = {"owid": "access.json", "who": "who-access.json"}


def fetch(url: str) -> bytes:
    """Return the body of ``url``; HTTP errors are raised by urllib."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def source_updates(contents: dict[str, bytes]) -> list[str]:
    """Return the update dates stated by the source, without duplicates."""
    if METADATA_NAME in contents:
        columns = json.loads(contents[METADATA_NAME])["columns"].values()
        return sorted({column["lastUpdated"] for column in columns})
    values = json.loads(contents[WHO_VALUES_NAME])["value"]
    return sorted({value["Date"][:10] for value in values})


def build_access_record(urls: dict[str, str], contents: dict[str, bytes]) -> dict:
    """Describe the downloaded version: access date, source updates and checksums."""
    return {
        "accessed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_last_updated": source_updates(contents),
        "files": {
            name: {"url": urls[name], "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in contents.items()
        },
    }


def download(
    dataset: str,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    fetcher: Callable[[str], bytes] = fetch,
) -> list[Path]:
    """Save the files of ``dataset`` and an access record; overwrite only if ``force``."""
    urls = DATASETS[dataset]
    names = [*urls, ACCESS_NAMES[dataset]]
    existing = [name for name in names if (raw_dir / name).exists()]
    if existing and not force:
        raise FileExistsError(f"{', '.join(existing)} already in {raw_dir}; use --force to replace")

    # Fetch and parse everything first, so that a failure leaves no partial download.
    contents = {name: fetcher(url) for name, url in urls.items()}
    record = json.dumps(build_access_record(urls, contents), indent=2).encode()

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, content in {**contents, ACCESS_NAMES[dataset]: record}.items():
        (raw_dir / name).write_bytes(content)
    return [raw_dir / name for name in names]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw beer consumption data.")
    parser.add_argument("--dataset", choices=DATASETS, help="default: all datasets")
    parser.add_argument("--force", action="store_true", help="replace existing raw files")
    args = parser.parse_args()
    refused = False
    for dataset in [args.dataset] if args.dataset else DATASETS:
        try:
            for path in download(dataset, force=args.force):
                print(f"Saved {path}")
        except FileExistsError as error:
            print(error)
            refused = True
    if refused:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
