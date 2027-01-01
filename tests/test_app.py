"""Tests of the application, offline and with fictitious data."""

import json
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from beer_per_adult import app_support
from beer_per_adult.app_support import (
    MAX_COUNTRIES,
    STUDIED_COUNTRIES,
    AppData,
    DataUnavailableError,
    build_chart,
    build_country_ranking,
    build_region_ranking,
    chart_colors,
    country_options,
    line_parts,
    load_app_data,
    reading_notes,
    select,
    source_summary,
)
from beer_per_adult.clean import VALUE_COLUMN
from beer_per_adult.download import CSV_NAME, DATASETS, METADATA_NAME, WHO_SOURCES_NAME
from beer_per_adult.rankings import CHANGE, LEVEL
from beer_per_adult.style import BEER_UNIT, COUNTRY_COLORS, UNIT

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
OTHERS = ("Aland", "Bland")
CODES = [f"ZZ{letter}" for letter in "ABCDEFGHI"]
VALUES = {1985: 2.0, 1986: 4.0, 1999: 3.0, 2000: 1.0, 2001: 1.5}
# Codes of the studied countries, then of Austria and Spain: rankings need real regions.
REAL_CODES = ["CMR", "DEU", "BEL", "CZE", "FRA", "NGA", "GAB", "AUT", "ESP"]


def fake_fetch(url: str, codes: list[str] = CODES, values: dict[int, float] = VALUES) -> bytes:
    """Return fictitious files: by default, from 2 to 4 litres, then to 1 in 2000."""
    rows = [
        (country, code, year, value)
        for country, code in zip(STUDIED_COUNTRIES + OTHERS, codes, strict=True)
        for year, value in values.items()
    ]
    csv = pd.DataFrame(rows, columns=["Entity", "Code", "Year", VALUE_COLUMN]).to_csv(index=False)
    title = "Old 1961-1999; New** 2000-2024"
    sources = {"value": [{"Code": f"DATASOURCE_GISAH{code}", "Title": title} for code in codes]}
    return {
        DATASETS["owid"][CSV_NAME]: csv.encode(),
        DATASETS["owid"][METADATA_NAME]: b'{"columns": {"beer": {"lastUpdated": "2026-05-22"}}}',
        DATASETS["who"][WHO_SOURCES_NAME]: json.dumps(sources).encode(),
    }[url]


@pytest.fixture
def data() -> AppData:
    return load_app_data(fake_fetch)


@pytest.fixture
def app(data: AppData, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    st.cache_data.clear()
    monkeypatch.setattr(app_support, "load_app_data", lambda: data)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_data_are_cleaned_without_filling_gaps(data: AppData) -> None:
    german = data.table[data.table["country"] == "Germany"]
    assert german["year"].to_list() == [1985, 1986, 1999, 2000, 2001]
    assert data.table.loc[data.table["country"] == "Czechia", "year"].min() == 1999
    assert data.source_updated == "2026-05-22"
    assert not data.matches_notebooks


@pytest.mark.parametrize("answer", [OSError("offline"), b"<html>maintenance</html>", b""])
def test_unusable_source_is_reported(answer: Exception | bytes) -> None:
    def broken(url: str) -> bytes:
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(DataUnavailableError):
        load_app_data(broken)


def test_changes_are_not_computed_across_sources(data: AppData) -> None:
    table = source_summary(select(data.table, ["Cameroon"], 1985, 2001), "litres_pure_alcohol")
    assert table["Years"].to_list() == ["1985-1999", "2000-2001"]
    assert table["Change"].to_list() == ["+50%", "+50%"]
    assert table["Highest (year)"].to_list() == ["4.00 (1986)", "1.50 (2001)"]
    assert table["Source"].to_list() == ["Old", "New"]


def test_rows_without_a_source_are_kept() -> None:
    def without_czech_source(url: str) -> bytes:
        return fake_fetch(url).replace(b"DATASOURCE_GISAHZZD", b"DATASOURCE_GISAHXXX")

    table = load_app_data(without_czech_source).table
    summary = source_summary(select(table, ["Czechia"], 1991, 2001), "litres_pure_alcohol")
    assert summary["Source"].to_list() == ["Not documented"]


def notes(data: AppData, country: str, first: int, last: int, unit: str = UNIT) -> str:
    return "\n".join(reading_notes(select(data.table, [country], first, last), first, last, unit))


def test_notes_depend_on_the_selection(data: AppData) -> None:
    assert notes(data, "Cameroon", 2000, 2000) == ""
    assert "Change of source between 1999 and 2000: Cameroon" in notes(data, "Cameroon", 1999, 2001)
    assert "series starts in 1985" in notes(data, "Cameroon", 1961, 1999)
    assert "unusual change" in notes(data, "Cameroon", 1985, 1999)
    assert "West Germany" in notes(data, "Germany", 1985, 1999)
    assert "West Germany" not in notes(data, "Germany", 1999, 2001)
    assert "shown from 1991" in notes(data, "Czechia", 1985, 1999)
    assert "4% alcohol" in notes(data, "Czechia", 2000, 2001, BEER_UNIT)


def test_notes_report_zeros_and_undocumented_sources(data: AppData) -> None:
    rows = select(data.table, ["Aland"], 2000, 2001).assign(
        litres_pure_alcohol=0.0, source="Not documented"
    )
    note = reading_notes(rows, 2000, 2001, UNIT)[0]
    assert "recorded as zero (2000-2001)" in note
    assert "not documented (2000-2001)" in note
    assert source_summary(rows, "litres_pure_alcohol")["Change"].to_list() == ["-"]


def test_studied_countries_come_first_and_keep_their_colour(data: AppData) -> None:
    assert country_options(data.table) == [*STUDIED_COUNTRIES, *OTHERS]
    colors = chart_colors(["Aland", "Cameroon", "Bland"])
    assert colors["Cameroon"] == COUNTRY_COLORS["Cameroon"]
    assert len(set(colors.values())) == 3
    assert len(set(chart_colors([f"Land {i}" for i in range(MAX_COUNTRIES)]).values())) == 8


def test_lines_continue_only_within_a_documented_source() -> None:
    def parts(*sources: str) -> int:
        rows = pd.DataFrame(
            {"country": "Aland", "year": range(1998, 1998 + len(sources)), "source": sources}
        )
        return line_parts(rows).nunique()

    assert parts("Same", "Same", "Same", "Same") == 1
    assert parts("Old", "Old", "New", "New") == 2
    assert parts("Old", "Old", "New", "Newer") == 3
    assert parts(*["Not documented"] * 4) == 2


def test_chart_interrupts_lines_and_starts_at_zero(data: AppData) -> None:
    chart = build_chart(select(data.table, ["Cameroon"], 1985, 2001), UNIT).to_dict()
    line = next(layer for layer in chart["layer"] if layer["mark"]["type"] == "line")
    assert line["encoding"]["detail"]["field"] == "part"
    assert line["encoding"]["y"]["scale"]["zero"] is True
    assert any(layer["mark"]["type"] == "rule" for layer in chart["layer"])
    # A layer without this scale would stretch the axis back to year 0.
    for layer in chart["layer"]:
        assert layer["encoding"]["x"]["scale"]["domain"] == [1984.5, 2001.5]
    recent = build_chart(select(data.table, ["Cameroon"], 2000, 2001), UNIT).to_dict()
    assert not any(layer["mark"]["type"] == "rule" for layer in recent["layer"])


def test_app_starts_with_the_main_countries(app: AppTest) -> None:
    assert not app.exception
    assert app.multiselect[0].value == ["Cameroon", "Germany", "Belgium"]
    assert app.multiselect[0].options[-1] == "Bland"
    assert app.table[0].value.index.unique().to_list() == ["Belgium", "Cameroon", "Germany"]
    assert "updated since the analysis" in app.info[0].value


def test_app_changes_unit_and_countries(app: AppTest) -> None:
    app.multiselect[0].set_value(["Czechia"])
    app.radio[0].set_value(BEER_UNIT).run()
    assert not app.exception
    assert app.table[0].value["Last"].to_list() == ["60.00", "30.00"]
    assert "4% alcohol" in app.warning[0].value


def test_app_handles_an_empty_selection(app: AppTest) -> None:
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert any("No data" in message.value for message in app.info)


def test_app_reports_an_unavailable_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> AppData:
        raise DataUnavailableError("offline")

    st.cache_data.clear()
    monkeypatch.setattr(app_support, "load_app_data", fail)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "cannot be reached" in app.error[0].value
    assert not app.table


def test_map_tab_changes_year_and_view(app: AppTest) -> None:
    assert app.slider[1].value == 2001
    app.slider[1].set_value(1999).run()
    assert not app.exception
    assert any("9 countries have a value in 1999" in w.value for w in app.warning)
    app.radio[1].set_value("Change since 2000").run()
    assert not app.exception
    assert any("not computed" in message.value for message in app.info)


def test_rankings_tab_without_recent_data(app: AppTest) -> None:
    assert any("Nothing can be ranked" in message.value for message in app.info)


def test_rankings_tab_changes_subject_and_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {year: 1.0 + (year - 2000) / 10 for year in range(2000, 2023)}
    recent = load_app_data(partial(fake_fetch, codes=REAL_CODES, values=values))
    st.cache_data.clear()
    monkeypatch.setattr(app_support, "load_app_data", lambda: recent)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 9
    app.selectbox(key="rank_zone").set_value("Middle Africa").run()
    assert app.dataframe[0].value["Country"].to_list() == ["Cameroon", "Gabon"]
    app.radio(key="rank_subject").set_value("Subregions")
    app.radio(key="rank_measure").set_value(CHANGE).run()
    assert not app.exception
    assert app.dataframe[0].value["Subregion"].to_list() == ["Western Europe"]
    assert app.dataframe[0].value["Median"].to_list() == pytest.approx([1.8])
    assert any("Middle Africa" in message.value for message in app.info)


def test_country_ranking_starts_at_zero_and_keeps_colours() -> None:
    names = [f"Land {i:02}" for i in range(20)] + ["Cameroon"]
    ranking = pd.DataFrame(
        {"Rank": 1, "Country": names[::-1], "Subregion": "North", "Litres": 2.0, "Note": "-"}
    )
    bars = build_country_ranking(ranking, LEVEL).to_dict()["layer"][0]["encoding"]
    assert bars["x"]["scale"]["zero"] is True
    assert len(bars["y"]["sort"]) == app_support.TOP_COUNTRIES
    colors = dict(zip(*bars["color"]["scale"].values(), strict=True))
    assert colors["Cameroon"] == COUNTRY_COLORS["Cameroon"]
    assert len(set(colors.values())) == 2


def test_region_ranking_shows_the_range_and_the_median() -> None:
    ranking = pd.DataFrame(
        {
            "Rank": [1],
            "Continent": ["Land"],
            "Median": [0.5],
            "Lowest": [-1.0],
            "Lowest country": ["Aland"],
            "Highest": [2.0],
            "Highest country": ["Bland"],
            "Countries ranked": [3],
            "Not ranked": [0],
        }
    )
    layers = build_region_ranking(ranking, "Continent", CHANGE).to_dict()["layer"]
    assert layers[0]["encoding"]["x2"]["field"] == "Highest"
    assert layers[1]["encoding"]["x"]["field"] == "Median"
    # The line of no change is only drawn for changes.
    assert len(layers) == 3
    assert len(build_region_ranking(ranking, "Continent", LEVEL).to_dict()["layer"]) == 2
