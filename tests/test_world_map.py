"""Tests of the world map, on fictitious countries."""

import pandas as pd
import pytest

from beer_per_adult.app_support import build_map, legend_html, map_classes
from beer_per_adult.clean import clean
from beer_per_adult.world_map import (
    CHANGE_COLORS,
    LEVEL_COLORS,
    NEW_SOURCE,
    NO_DATA,
    ZERO,
    add_values,
    change_map,
    level_map,
    year_ranges,
)

RING = [[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]
SHAPES = {
    "features": [
        {
            "properties": {"iso3": code, "name": name},
            "geometry": {"type": "MultiPolygon", "coordinates": [[RING]]},
        }
        for code, name in (("AAA", "Aland"), ("QQQ", "Elsewhere"), (None, "No code"))
    ]
}


def table(values: dict[int, float], sources: dict[int, str] | None = None) -> pd.DataFrame:
    """Return the cleaned series of one country, whose source starts in each given year."""
    raw = pd.DataFrame(
        {
            "country": "Aland",
            "iso3": "AAA",
            "year": list(values),
            "litres_pure_alcohol": list(values.values()),
            "decimals": 1,
        }
    )
    named = pd.Series(sources or {2000: "Only"}).reindex(raw["year"]).ffill().dropna()
    return clean(raw, named.rename("source").reset_index().assign(iso3="AAA"), countries=None)


def recent(first: float, last: float) -> dict[int, float]:
    """Return a series with one level until 2010 and another one since."""
    return {year: first if year < 2010 else last for year in range(2000, 2023)}


def change(data: pd.DataFrame) -> pd.Series:
    return change_map(data).set_index("Country").loc["Aland"]


def test_year_ranges() -> None:
    assert year_ranges(pd.Series([1995, 1990, 1992, 1991])) == "1990-1992, 1995"


@pytest.mark.parametrize(
    ("litres", "label"),
    [(0, ZERO), (0.01, "Up to 0.5"), (0.5, "Up to 0.5"), (3.2, "3 to 5"), (12, "More than 7")],
)
def test_level_classes(litres: float, label: str) -> None:
    rows = level_map(table({2020: litres, 2021: 1.0}), 2020)
    assert rows["Class"].to_list() == [label]


def test_level_ignores_missing_years() -> None:
    assert level_map(table({2000: 1.0, 2002: 1.0}), 2001).empty


def test_level_note_gives_the_reservations() -> None:
    data = table({2000: 1.0, 2001: 2.0, 2002: 0.0}, {2000: "Old", 2001: "New"})
    assert level_map(data, 2000)["Note"].item() == "-"
    assert "new source" in level_map(data, 2001)["Note"].item()
    assert "Unusual change" in level_map(data, 2001)["Note"].item()
    assert "data are absent" in level_map(data, 2002)["Note"].item()


def test_change_compares_two_means() -> None:
    row = change(table(recent(2.0, 3.5)))
    assert row["Class"] == "Up by 1 to 2"
    assert row["Change"] == "+1.50 (+75%)"
    assert "2010" in row["Note"]
    assert change(table(recent(2.0, 2.1)))["Class"] == "Within 0.25"
    assert change(table(recent(5.0, 2.0)))["Class"] == "Down by more than 2"


def test_change_ignores_the_period_before_2000() -> None:
    before = {year: 9.0 for year in range(1990, 2000)}
    row = change(table(before | recent(2.0, 2.0), {1990: "Old", 2000: "New"}))
    assert row["Class"] == "Within 0.25"


@pytest.mark.parametrize("sources", [{2000: "Old", 2005: "New"}, {2005: "New"}])
def test_change_is_not_computed_across_sources(sources: dict[int, str]) -> None:
    row = change(table(recent(2.0, 4.0), sources))
    assert row["Class"] == NEW_SOURCE
    assert row["Change"] == "-"
    assert "2005" in row["Note"]


def test_change_needs_enough_years_and_a_positive_value() -> None:
    late = {year: 1.0 for year in range(2010, 2023)}
    assert change(table(late, {2010: "Only"}))["Class"] == NO_DATA
    assert change(table(recent(0.0, 0.0)))["Class"] == ZERO
    # A percentage from zero does not exist.
    assert change(table(recent(0.0, 1.0)))["Change"] == "+1.00"


def test_territories_without_data_are_kept_apart_from_zeros() -> None:
    features = add_values(SHAPES, level_map(table({2020: 0.0}), 2020))
    assert [(f["Country"], f["Class"]) for f in features] == [
        ("Aland", ZERO),
        ("Elsewhere", NO_DATA),
        ("No code", NO_DATA),
    ]


def test_map_and_legend_share_their_classes() -> None:
    rows = level_map(table({2020: 0.0}), 2020)
    classes = map_classes(rows, LEVEL_COLORS)
    assert list(classes) == [*LEVEL_COLORS, ZERO, NO_DATA]
    legend = legend_html(classes)
    assert all(name in legend and color in legend for name, color in classes.items())
    chart = build_map(SHAPES, rows, classes)
    assert chart["encoding"]["color"]["scale"]["domain"] == list(classes)
    assert chart["projection"]["type"] == "equalEarth"
    assert len(chart["data"]["values"]) == len(SHAPES["features"])


def test_unused_special_classes_are_not_in_the_legend() -> None:
    rows = change_map(table(recent(1.0, 2.0)))
    assert list(map_classes(rows, CHANGE_COLORS)) == [*CHANGE_COLORS, NO_DATA]
