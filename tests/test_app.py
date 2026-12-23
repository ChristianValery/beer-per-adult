"""Tests of the application, offline and with fictitious data."""

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from beer_per_adult import app_support
from beer_per_adult.app_support import (
    APP_COUNTRIES,
    AppData,
    DataUnavailableError,
    build_chart,
    load_app_data,
    reading_notes,
    select,
    source_summary,
)
from beer_per_adult.clean import VALUE_COLUMN
from beer_per_adult.download import CSV_NAME, DATASETS, METADATA_NAME, WHO_SOURCES_NAME
from beer_per_adult.style import BEER_UNIT, UNIT

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
CODES = [f"ZZ{letter}" for letter in "ABCDEFG"]


def fake_fetch(url: str) -> bytes:
    """Return fictitious files: every country goes from 2 to 4 litres, then to 1 in 2000."""
    values = {1985: 2.0, 1986: 4.0, 1999: 3.0, 2000: 1.0, 2001: 1.5}
    rows = [
        (country, code, year, value)
        for country, code in zip(APP_COUNTRIES, CODES, strict=True)
        for year, value in values.items()
    ]
    csv = pd.DataFrame(rows, columns=["Entity", "Code", "Year", VALUE_COLUMN]).to_csv(index=False)
    title = "Old 1961-1999; New** 2000-2024"
    sources = {"value": [{"Code": f"DATASOURCE_GISAH{code}", "Title": title} for code in CODES]}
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


def test_notes_depend_on_the_selection() -> None:
    assert reading_notes(["Cameroon"], 2000, 2022, UNIT) == []
    assert reading_notes(["Germany"], 1991, 1999, UNIT) == []
    assert "West Germany" in reading_notes(["Germany"], 1990, 1999, UNIT)[0]
    assert "change source" in reading_notes(["Cameroon"], 1999, 2000, UNIT)[0]
    assert "1963" in reading_notes(["Belgium"], 1961, 1999, UNIT)[0]
    assert "before 1993" in reading_notes(["Czechia"], 1992, 1999, UNIT)[0]
    assert "4% alcohol" in reading_notes(["Czechia"], 2000, 2022, BEER_UNIT)[0]
    assert reading_notes(["Czechia"], 2000, 2022, UNIT) == []


def test_chart_interrupts_lines_and_starts_at_zero(data: AppData) -> None:
    chart = build_chart(select(data.table, ["Cameroon"], 1985, 2001), UNIT).to_dict()
    line = next(layer for layer in chart["layer"] if layer["mark"]["type"] == "line")
    assert line["encoding"]["detail"]["field"] == "period"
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
    assert "Namibia" not in app.multiselect[0].options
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
    assert "No data" in app.info[-1].value


def test_app_reports_an_unavailable_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> AppData:
        raise DataUnavailableError("offline")

    st.cache_data.clear()
    monkeypatch.setattr(app_support, "load_app_data", fail)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "cannot be reached" in app.error[0].value
    assert not app.table
