"""Tests of the rankings, on fictitious countries."""

import pandas as pd
import pytest

from beer_per_adult.rankings import (
    CHANGE,
    CONTINENT,
    LEVEL,
    MISSING,
    NEW_SOURCE,
    SUBREGION,
    WORLD,
    ZERO,
    country_values,
    in_zone,
    rank_countries,
    rank_regions,
    region_table,
    small_regions,
    unranked,
)

# Level until 2010, level since, and subregion.
LANDS = {
    "Aland": (1.0, 2.0, "North"),
    "Bland": (5.0, 3.0, "North"),
    "Cland": (4.0, 7.0, "North"),
    "Dland": (2.0, 2.0, "South"),
}
CODES = {country: f"{country[0] * 3}" for country in LANDS}


@pytest.fixture
def data() -> pd.DataFrame:
    rows = [
        (country, CODES[country], year, early if year < 2010 else late, "Only", False)
        for country, (early, late, _) in LANDS.items()
        for year in range(2000, 2023)
    ]
    columns = ["country", "iso3", "year", "litres_pure_alcohol", "source", "is_jump"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def regions() -> pd.DataFrame:
    properties = [
        {"iso3": CODES[country], "continent": "Land", "subregion": subregion}
        for country, (*_, subregion) in LANDS.items()
    ]
    return region_table({"features": [{"properties": p} for p in properties]})


def test_countries_are_ranked_by_level_or_change(data, regions) -> None:
    levels = rank_countries(country_values(data, regions, LEVEL))
    assert levels["Country"].to_list() == ["Cland", "Bland", "Aland", "Dland"]
    assert levels["Rank"].to_list() == [1, 2, 3, 3]
    changes = rank_countries(country_values(data, regions, CHANGE), descending=False)
    assert changes["Country"].to_list() == ["Bland", "Dland", "Aland", "Cland"]
    assert changes["Litres"].to_list() == pytest.approx([-2, 0, 1, 3])


def test_zone_keeps_its_own_ranks(data, regions) -> None:
    values = country_values(data, regions, LEVEL)
    assert len(in_zone(values, WORLD)) == len(in_zone(values, "Land")) == 4
    south = rank_countries(in_zone(values, "South"))
    assert south[["Rank", "Country"]].to_numpy().tolist() == [[1, "Dland"]]


def test_region_is_its_median_country(data, regions) -> None:
    values = country_values(data, regions, LEVEL)
    north = rank_regions(values, SUBREGION).iloc[0]
    assert (north[SUBREGION], north["Median"]) == ("North", 3)
    assert (north["Lowest country"], north["Highest country"]) == ("Aland", "Cland")
    assert small_regions(values, SUBREGION) == ["South"]
    assert rank_regions(values, CONTINENT)["Median"].to_list() == [2.5]


def test_doubtful_countries_are_listed_apart(data, regions) -> None:
    year, country = data["year"], data["country"]
    data.loc[(country == "Aland") & (year == 2020), "litres_pure_alcohol"] = 0
    data.loc[(country == "Bland") & (year >= 2010), "source"] = "Other"
    data.loc[(country == "Cland") & year.between(2018, 2019), "litres_pure_alcohol"] = None
    values = country_values(data, regions, CHANGE)
    assert unranked(values) == {ZERO: ["Aland"], NEW_SOURCE: ["Bland"], MISSING: ["Cland"]}
    assert rank_countries(values)["Country"].to_list() == ["Dland"]
    assert rank_regions(values, SUBREGION).empty
    # A change of source does not prevent a comparison of recent levels.
    assert NEW_SOURCE not in unranked(country_values(data, regions, LEVEL))


def test_unusual_changes_are_mentioned(data, regions) -> None:
    data["is_jump"] = (data["country"] == "Aland") & (data["year"] == 2010)
    notes = rank_countries(country_values(data, regions, CHANGE)).set_index("Country")["Note"]
    assert notes["Aland"].endswith("2010")
    assert notes["Bland"] == "-"


def test_country_without_a_region_stays_in_the_world(data, regions) -> None:
    values = country_values(data, regions[regions["iso3"] != "AAA"], LEVEL)
    assert "Aland" in rank_countries(values)["Country"].to_list()
