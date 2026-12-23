"""Cleaning tests, on a fictitious sample (no WHO data)."""

from pathlib import Path

import pandas as pd
import pytest

from beer_per_adult.clean import clean, load_raw

SAMPLE = Path(__file__).parent / "sample.csv"
COUNTRIES = ("Zeroland", "Gapland")


@pytest.fixture
def raw() -> pd.DataFrame:
    return load_raw(SAMPLE)


@pytest.fixture
def cleaned(raw: pd.DataFrame) -> pd.DataFrame:
    return clean(raw, COUNTRIES)


def test_columns_and_order(cleaned: pd.DataFrame) -> None:
    assert list(cleaned.columns) == [
        "country",
        "iso3",
        "year",
        "litres_pure_alcohol",
        "litres_beer_equiv",
        "quality_flag",
    ]
    assert list(zip(cleaned["country"], cleaned["year"], strict=True)) == [
        ("Gapland", 1989),
        ("Gapland", 1990),
        ("Gapland", 1991),
        ("Zeroland", 2000),
        ("Zeroland", 2001),
    ]


def test_conversion_to_litres_of_beer(cleaned: pd.DataFrame) -> None:
    row = cleaned[(cleaned["country"] == "Zeroland") & (cleaned["year"] == 2001)].iloc[0]
    assert row["litres_beer_equiv"] == pytest.approx(10)


def test_zero_is_kept_and_flagged(cleaned: pd.DataFrame) -> None:
    row = cleaned[(cleaned["country"] == "Zeroland") & (cleaned["year"] == 2000)].iloc[0]
    assert row["litres_pure_alcohol"] == 0
    assert row["quality_flag"] == "suspect_zero"


def test_missing_year_is_flagged_not_interpolated(cleaned: pd.DataFrame) -> None:
    gap = cleaned[cleaned["country"] == "Gapland"].set_index("year")
    assert pd.isna(gap.loc[1990, "litres_pure_alcohol"])
    assert pd.isna(gap.loc[1990, "litres_beer_equiv"])
    assert gap["quality_flag"].to_list() == ["ok", "missing", "ok"]


def test_empty_source_value_is_flagged_missing(raw: pd.DataFrame) -> None:
    raw.loc[raw["year"] == 2001, "litres_pure_alcohol"] = float("nan")
    cleaned = clean(raw, ("Zeroland",))
    assert cleaned["quality_flag"].to_list() == ["suspect_zero", "missing"]


def test_duplicates_are_rejected(raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        clean(pd.concat([raw, raw.head(1)]), COUNTRIES)


def test_absent_country_is_rejected(raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Atlantis"):
        clean(raw, ("Atlantis",))


def test_unexpected_columns_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "changed.csv"
    path.write_text("Entity,Code,Year,Wine\nZeroland,ZZA,2000,1\n")
    with pytest.raises(ValueError, match="Unexpected columns"):
        load_raw(path)
