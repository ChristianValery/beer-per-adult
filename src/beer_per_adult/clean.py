"""Clean the raw data: column names, units and quality flags.

No value is ever corrected or interpolated; doubtful ones are only flagged.

Usage: python -m beer_per_adult.clean
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from beer_per_adult.download import CSV_NAME, RAW_DIR, WHO_SOURCES_NAME, WHO_VALUES_NAME

PROCESSED_PATH = RAW_DIR.parent / "processed" / "beer.csv"

# Beer is assumed to contain 5% of pure alcohol by volume.
ALCOHOL_SHARE = 0.05

VALUE_COLUMN = (
    "Alcohol, recorded per capita (15+) consumption (in litres of pure alcohol), "
    "by beverage type - Beverage types: Beer"
)
RAW_COLUMNS = {
    "Entity": "country",
    "Code": "iso3",
    "Year": "year",
    VALUE_COLUMN: "litres_pure_alcohol",
}

OUTPUT_COLUMNS = [
    "country",
    "iso3",
    "year",
    "litres_pure_alcohol",
    "litres_beer_equiv",
    "quality_flag",
    "decimals",
    "log_change",
    "is_jump",
    "source",
    "is_source_change",
]

MAIN_COUNTRIES = ("Cameroon", "Germany", "Belgium")
COMPARISON_COUNTRIES = ("Czechia", "France", "Nigeria", "Gabon")
# Only used to study data quality, never in the comparison between countries.
QUALITY_COUNTRIES = ("Namibia", "South Africa")
COUNTRIES = MAIN_COUNTRIES + COMPARISON_COUNTRIES + QUALITY_COUNTRIES

FLAG_OK = "ok"
FLAG_ZERO = "suspect_zero"
FLAG_NEAR_ZERO = "suspect_near_zero"
FLAG_MISSING = "missing"

# A positive value is "near zero" below this share of the country's own median since 2000.
# A threshold in litres would wrongly flag countries where little beer is really drunk.
NEAR_ZERO_SHARE = 0.05
REFERENCE_YEAR = 2000

# A jump must be large in relative terms (log change) and in litres of pure alcohol.
LOG_THRESHOLD = 0.35
LITRES_THRESHOLD = 0.3

SOURCE_PERIOD = re.compile(r"^(?P<source>.+?)\s*(?P<start>\d{4})\s*-\s*(?P<end>\d{4})$")


def load_raw(path: Path = RAW_DIR / CSV_NAME) -> pd.DataFrame:
    """Read the raw CSV, rename its columns and count the published decimals.

    Rows and values are left unchanged. Decimals are counted on the text of the file,
    where trailing zeros are already absent: 4.90 is published as 4.9.
    """
    raw = pd.read_csv(path, dtype={VALUE_COLUMN: str})
    if set(raw.columns) != set(RAW_COLUMNS):
        raise ValueError(f"Unexpected columns in {path}: {list(raw.columns)}")
    data = raw.rename(columns=RAW_COLUMNS)[list(RAW_COLUMNS.values())]
    text = data["litres_pure_alcohol"]
    data["decimals"] = text.str.partition(".")[2].str.len().astype("Int64")
    data["litres_pure_alcohol"] = pd.to_numeric(text)
    return data


def parse_source_periods(description: str) -> list[tuple[str, int, int]]:
    """Split a WHO description such as "FAO 1961-1999; IWSR 2000-2024" into periods."""
    parts = (SOURCE_PERIOD.match(part.strip()) for part in description.split(";"))
    return [(part["source"], int(part["start"]), int(part["end"])) for part in parts if part]


def load_sources(path: Path = RAW_DIR / WHO_SOURCES_NAME) -> pd.DataFrame:
    """Return the source documented by the WHO for each country and year."""
    entries = json.loads(path.read_text(encoding="utf-8"))["value"]
    rows = [
        (entry["Code"].removeprefix("DATASOURCE_GISAH"), year, source)
        for entry in entries
        for source, start, end in parse_source_periods(entry["Title"])
        for year in range(start, end + 1)
    ]
    sources = pd.DataFrame(rows, columns=["iso3", "year", "source"])
    # Overlapping periods are contradictory: keep both names rather than choose one.
    return sources.groupby(["iso3", "year"], as_index=False)["source"].agg(" / ".join)


def load_who_values(path: Path = RAW_DIR / WHO_VALUES_NAME) -> pd.DataFrame:
    """Return the values of the WHO API, which may be more recent than the raw CSV."""
    entries = json.loads(path.read_text(encoding="utf-8"))["value"]
    rows = [
        (entry["SpatialDim"], entry["TimeDim"], entry["NumericValue"], entry["Date"][:10])
        for entry in entries
    ]
    return pd.DataFrame(rows, columns=["iso3", "year", "who_litres_pure_alcohol", "who_updated"])


def select_countries(data: pd.DataFrame, countries: tuple[str, ...]) -> pd.DataFrame:
    """Keep the given countries, failing if one of them is absent."""
    absent = set(countries) - set(data["country"])
    if absent:
        raise ValueError(f"Countries not found: {sorted(absent)}")
    return data[data["country"].isin(countries)]


def add_missing_years(data: pd.DataFrame) -> pd.DataFrame:
    """Add an empty row for each year absent between a country's first and last years."""
    if data.duplicated(["country", "year"]).any():
        raise ValueError("Duplicate country-year rows")
    keys = [
        (country, iso3, year)
        for (country, iso3), years in data.groupby(["country", "iso3"])["year"]
        for year in range(years.min(), years.max() + 1)
    ]
    full = pd.DataFrame(keys, columns=["country", "iso3", "year"])
    return full.merge(data, how="left", on=["country", "iso3", "year"], validate="1:1")


def flag_quality(data: pd.DataFrame) -> pd.Series:
    """Flag missing, zero and near-zero values; a flagged value is suspect, not proven wrong."""
    litres = data["litres_pure_alcohol"]
    recent = litres.where(data["year"] >= REFERENCE_YEAR)
    reference = recent.groupby(data["country"]).transform("median")
    flags = pd.Series(FLAG_OK, index=data.index)
    return (
        flags.mask(litres < NEAR_ZERO_SHARE * reference, FLAG_NEAR_ZERO)
        .mask(litres.eq(0), FLAG_ZERO)
        .mask(litres.isna(), FLAG_MISSING)
    )


def yearly_log_change(data: pd.DataFrame) -> pd.Series:
    """Return the log change from the previous year, undefined next to a zero or a gap."""
    litres = data["litres_pure_alcohol"]
    return np.log(litres.where(litres > 0)).groupby(data["country"]).diff()


def flag_jumps(
    data: pd.DataFrame,
    log_threshold: float = LOG_THRESHOLD,
    litres_threshold: float = LITRES_THRESHOLD,
) -> pd.Series:
    """Flag yearly changes above both thresholds."""
    litres_change = data.groupby("country")["litres_pure_alcohol"].diff()
    return (yearly_log_change(data).abs() > log_threshold) & (
        litres_change.abs() > litres_threshold
    )


def flag_source_changes(data: pd.DataFrame) -> pd.Series:
    """Flag the first year of a new source, when both sources are documented."""
    previous = data.groupby("country")["source"].shift()
    return data["source"].notna() & previous.notna() & (data["source"] != previous)


def clean(
    raw: pd.DataFrame, sources: pd.DataFrame, countries: tuple[str, ...] | None = COUNTRIES
) -> pd.DataFrame:
    """Return the tidy table for ``countries``, sorted by country and year.

    ``None`` keeps every row with a country code: aggregates such as "World" have none.
    """
    selected = (
        raw.dropna(subset=["iso3"]) if countries is None else select_countries(raw, countries)
    )
    data = add_missing_years(selected)
    data = data.merge(sources, how="left", on=["iso3", "year"], validate="m:1")
    data["litres_beer_equiv"] = data["litres_pure_alcohol"] / ALCOHOL_SHARE
    data["quality_flag"] = flag_quality(data)
    data["log_change"] = yearly_log_change(data)
    data["is_jump"] = flag_jumps(data)
    data["is_source_change"] = flag_source_changes(data)
    return data[OUTPUT_COLUMNS]


def main() -> None:
    data = clean(load_raw(), load_sources())
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {PROCESSED_PATH} ({len(data)} rows)")
    print(data.groupby(["country", "quality_flag"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
