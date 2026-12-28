"""Tests of the control comparison, on series built to match the controls."""

import pandas as pd
import pytest

from beer_per_adult.checks import CONTROLS, compare, countries_without_shape


@pytest.fixture
def matching() -> pd.DataFrame:
    """Constant series with the expected years and 2022 values."""
    return pd.DataFrame(
        [
            (country, year, control["value_2022"])
            for country, control in CONTROLS.iterrows()
            for year in range(int(control["first_year"]), int(control["last_year"]) + 1)
        ],
        columns=["country", "year", "litres_pure_alcohol"],
    )


def failures(raw: pd.DataFrame) -> set[tuple[str, str]]:
    table = compare(raw)
    assert len(table) == CONTROLS.size
    failed = table[~table["match"]]
    return set(zip(failed["country"], failed["control"], strict=True))


def test_matching_data_passes(matching: pd.DataFrame) -> None:
    assert failures(matching) == set()


def test_changed_value_is_detected(matching: pd.DataFrame) -> None:
    changed = (matching["country"] == "Germany") & (matching["year"] == 2022)
    matching.loc[changed, "litres_pure_alcohol"] += 0.00001
    assert failures(matching) == {("Germany", "value_2022")}


def test_missing_row_is_detected(matching: pd.DataFrame) -> None:
    dropped = (matching["country"] == "Belgium") & (matching["year"] == 1980)
    assert failures(matching[~dropped]) == {("Belgium", "rows")}


def test_absent_country_fails_every_control(matching: pd.DataFrame) -> None:
    assert failures(matching[matching["country"] != "Cameroon"]) == {
        ("Cameroon", control) for control in CONTROLS.columns
    }


def test_country_absent_from_the_map_is_reported() -> None:
    raw = pd.DataFrame({"country": ["Aland", "Bland", "World"], "iso3": ["AAA", "BBB", None]})
    shapes = {"features": [{"properties": {"iso3": "AAA"}}, {"properties": {"iso3": None}}]}
    assert countries_without_shape(raw, shapes) == ["Bland"]
