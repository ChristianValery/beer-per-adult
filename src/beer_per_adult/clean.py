"""Clean the raw data: column names, units and quality flags.

No value is ever corrected or interpolated; doubtful ones are only flagged.

Usage: python -m beer_per_adult.clean
"""

from pathlib import Path

import pandas as pd

from beer_per_adult.download import CSV_NAME, RAW_DIR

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

MAIN_COUNTRIES = ("Cameroon", "Germany", "Belgium")
COMPARISON_COUNTRIES = ("Czechia", "France", "Nigeria", "Gabon")
# Only used to study data quality, never in the comparison between countries.
QUALITY_COUNTRIES = ("Namibia", "South Africa")
COUNTRIES = MAIN_COUNTRIES + COMPARISON_COUNTRIES + QUALITY_COUNTRIES

FLAG_OK = "ok"
FLAG_ZERO = "suspect_zero"
FLAG_MISSING = "missing"


def load_raw(path: Path = RAW_DIR / CSV_NAME) -> pd.DataFrame:
    """Read the raw CSV and rename its columns; rows and values are left unchanged."""
    raw = pd.read_csv(path)
    if set(raw.columns) != set(RAW_COLUMNS):
        raise ValueError(f"Unexpected columns in {path}: {list(raw.columns)}")
    return raw.rename(columns=RAW_COLUMNS)[list(RAW_COLUMNS.values())]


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


def flag_quality(litres: pd.Series) -> pd.Series:
    """Flag missing values and exact zeros; a zero is suspect, not proven wrong."""
    flags = pd.Series(FLAG_OK, index=litres.index)
    return flags.mask(litres.eq(0), FLAG_ZERO).mask(litres.isna(), FLAG_MISSING)


def clean(raw: pd.DataFrame, countries: tuple[str, ...] = COUNTRIES) -> pd.DataFrame:
    """Return the tidy table for ``countries``, sorted by country and year."""
    data = add_missing_years(select_countries(raw, countries))
    data["litres_beer_equiv"] = data["litres_pure_alcohol"] / ALCOHOL_SHARE
    data["quality_flag"] = flag_quality(data["litres_pure_alcohol"])
    return data


def main() -> None:
    data = clean(load_raw())
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {PROCESSED_PATH} ({len(data)} rows)")
    print(data.groupby(["country", "quality_flag"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
