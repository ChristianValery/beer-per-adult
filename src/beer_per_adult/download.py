"""Download the raw data and record when and from where it was obtained.

Usage: python -m beer_per_adult.download [--force]
"""

import argparse
import hashlib
import json
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

BASE_URL = "https://ourworldindata.org/grapher/beer-consumption-per-person"
QUERY = "?v=1&csvType=full&useColumnShortNames=false"
CSV_URL = f"{BASE_URL}.csv{QUERY}"
METADATA_URL = f"{BASE_URL}.metadata.json{QUERY}"

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
CSV_NAME = "beer-consumption-per-person.csv"
METADATA_NAME = "beer-consumption-per-person.metadata.json"
ACCESS_NAME = "access.json"


def fetch(url: str) -> bytes:
    """Return the body of ``url``; HTTP errors are raised by urllib."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def build_access_record(csv: bytes, metadata: bytes) -> dict[str, str | list[str]]:
    """Describe the downloaded version: access date, source update and checksum."""
    columns = json.loads(metadata)["columns"].values()
    return {
        "csv_url": CSV_URL,
        "metadata_url": METADATA_URL,
        "accessed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_last_updated": sorted({column["lastUpdated"] for column in columns}),
        "csv_sha256": hashlib.sha256(csv).hexdigest(),
    }


def download(
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    fetcher: Callable[[str], bytes] = fetch,
) -> Path:
    """Save the CSV, its metadata and an access record; never overwrite unless ``force``."""
    names = (CSV_NAME, METADATA_NAME, ACCESS_NAME)
    existing = [name for name in names if (raw_dir / name).exists()]
    if existing and not force:
        raise FileExistsError(f"{', '.join(existing)} already in {raw_dir}; use --force to replace")

    # Fetch and parse everything first, so that a failure leaves no partial download.
    csv, metadata = fetcher(CSV_URL), fetcher(METADATA_URL)
    record = json.dumps(build_access_record(csv, metadata), indent=2).encode()

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, content in zip(names, (csv, metadata, record), strict=True):
        (raw_dir / name).write_bytes(content)
    return raw_dir / CSV_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw beer consumption data.")
    parser.add_argument("--force", action="store_true", help="replace existing raw files")
    try:
        print(f"Saved {download(force=parser.parse_args().force)}")
    except FileExistsError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
