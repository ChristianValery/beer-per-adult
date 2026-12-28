"""Cleaning tests, on a fictitious sample (no WHO data)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from beer_per_adult.clean import (
    OUTPUT_COLUMNS,
    clean,
    flag_jumps,
    load_raw,
    load_sources,
    load_who_values,
    parse_source_periods,
)

SAMPLE = Path(__file__).parent / "sample.csv"
COUNTRIES = ("Zeroland", "Gapland")


@pytest.fixture
def raw() -> pd.DataFrame:
    return load_raw(SAMPLE)


@pytest.fixture
def sources() -> pd.DataFrame:
    return pd.DataFrame(
        [("ZZA", 2000, "Old"), ("ZZA", 2001, "New"), ("ZZB", 1991, "Only")],
        columns=["iso3", "year", "source"],
    )


@pytest.fixture
def cleaned(raw: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    return clean(raw, sources, COUNTRIES)


def series(*values: float | None, first_year: int = 2000) -> pd.DataFrame:
    """Return one fictitious country with the given yearly values."""
    return pd.DataFrame(
        {
            "country": "Testland",
            "iso3": "ZZT",
            "year": range(first_year, first_year + len(values)),
            "litres_pure_alcohol": values,
            "decimals": 1,
        }
    )


def test_columns_and_order(cleaned: pd.DataFrame) -> None:
    assert list(cleaned.columns) == OUTPUT_COLUMNS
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


def test_empty_source_value_is_flagged_missing(raw: pd.DataFrame, sources: pd.DataFrame) -> None:
    raw.loc[raw["year"] == 2001, "litres_pure_alcohol"] = float("nan")
    cleaned = clean(raw, sources, ("Zeroland",))
    assert cleaned["quality_flag"].to_list() == ["suspect_zero", "missing"]


def test_duplicates_are_rejected(raw: pd.DataFrame, sources: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        clean(pd.concat([raw, raw.head(1)]), sources, COUNTRIES)


def test_absent_country_is_rejected(raw: pd.DataFrame, sources: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Atlantis"):
        clean(raw, sources, ("Atlantis",))


def test_unexpected_columns_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "changed.csv"
    path.write_text("Entity,Code,Year,Wine\nZeroland,ZZA,2000,1\n")
    with pytest.raises(ValueError, match="Unexpected columns"):
        load_raw(path)


def test_decimals_are_counted_on_the_published_text(tmp_path: Path) -> None:
    header = SAMPLE.read_text().splitlines()[0]
    path = tmp_path / "decimals.csv"
    path.write_text(f"{header}\nA,AAA,2000,2\nA,AAA,2001,2.05\nA,AAA,2002,2.1820990\nA,AAA,2003,\n")
    data = load_raw(path)
    assert data["decimals"].to_list()[:3] == [0, 2, 7]
    assert pd.isna(data["decimals"].iloc[3])


def test_near_zero_is_relative_to_the_country(sources: pd.DataFrame) -> None:
    high = clean(series(0.04, 3, 3, 3, first_year=1999), sources, ("Testland",))
    low = clean(series(0.04, 0.05, 0.05, 0.05, first_year=1999), sources, ("Testland",))
    assert high["quality_flag"].to_list() == ["suspect_near_zero", "ok", "ok", "ok"]
    assert set(low["quality_flag"]) == {"ok"}


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (1.0, 2.0, True),
        (2.0, 1.0, True),
        (0.1, 0.2, False),  # large ratio, few litres
        (8.0, 9.0, False),  # many litres, small ratio
        (0.0, 2.0, False),  # log undefined: reported by quality_flag instead
        (None, 2.0, False),
    ],
)
def test_jump_needs_both_thresholds(before: float | None, after: float, expected: bool) -> None:
    assert flag_jumps(series(before, after)).to_list() == [False, expected]


def test_jump_thresholds_can_be_changed() -> None:
    assert flag_jumps(series(5.02, 4.01)).to_list() == [False, False]
    assert flag_jumps(series(5.02, 4.01), log_threshold=0.2).to_list() == [False, True]


def test_changes_are_not_computed_across_countries(cleaned: pd.DataFrame) -> None:
    first = cleaned.groupby("country").head(1)
    assert first["log_change"].isna().all()
    assert not first["is_source_change"].any()


def test_source_change_needs_two_documented_sources(cleaned: pd.DataFrame) -> None:
    changes = cleaned[cleaned["is_source_change"]]
    assert list(zip(changes["country"], changes["year"], strict=True)) == [("Zeroland", 2001)]


def test_source_periods_are_parsed() -> None:
    text = "FAO (UN) 1985 -1999; merged (A, imputed data**) 2000-2024; Missing data were imputed."
    assert parse_source_periods(text) == [
        ("FAO (UN)", 1985, 1999),
        ("merged (A, imputed data**)", 2000, 2024),
    ]
    assert parse_source_periods("No data") == []


def test_sources_are_loaded_by_year(tmp_path: Path) -> None:
    path = tmp_path / "sources.json"
    entry = {"Code": "DATASOURCE_GISAHZZA", "Title": "Old 1998-1999; New 1999-2000"}
    path.write_text(json.dumps({"value": [entry]}))
    assert load_sources(path)["source"].to_list() == ["Old", "Old / New", "New"]


def test_who_values_are_loaded(tmp_path: Path) -> None:
    path = tmp_path / "values.json"
    entry = {
        "SpatialDim": "ZZA",
        "TimeDim": 2000,
        "NumericValue": 1.25,
        "Date": "2026-07-06T09:45:17+02:00",
    }
    path.write_text(json.dumps({"value": [entry]}))
    assert load_who_values(path).iloc[0].to_list() == ["ZZA", 2000, 1.25, "2026-07-06"]


def test_all_countries_are_kept_with_the_same_values(
    raw: pd.DataFrame, sources: pd.DataFrame, cleaned: pd.DataFrame
) -> None:
    world = clean(raw, sources, countries=None)
    # "Otherland" has no code in the sample, like an aggregate.
    pd.testing.assert_frame_equal(world, cleaned)


def test_country_with_only_zeros_is_flagged(sources: pd.DataFrame) -> None:
    flags = clean(series(0, 0, 0), sources, countries=None)["quality_flag"]
    assert flags.to_list() == ["suspect_zero"] * 3
