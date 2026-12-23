"""Tests of the summaries, on fictitious data."""

import pandas as pd
import pytest

from beer_per_adult.analysis import (
    all_countries,
    completeness,
    implied_alcohol_content,
    jump_sensitivity,
    revision_summary,
    yearly_signals,
)

SOURCES = pd.DataFrame(
    [("AAA", 1999, "Old"), ("AAA", 2000, "New")], columns=["iso3", "year", "source"]
)


@pytest.fixture
def raw() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("Aland", "AAA", 1999, 1.0, 0),
            ("Aland", "AAA", 2000, 2.1234567, 7),
            ("Bland", "BBB", 1999, 5.0, 0),
            ("Bland", "BBB", 2000, 4.0, 0),
        ],
        columns=["country", "iso3", "year", "litres_pure_alcohol", "decimals"],
    )


def test_completeness() -> None:
    data = pd.DataFrame(
        {"country": "Aland", "year": [1999, 2000], "quality_flag": ["ok", "missing"]}
    )
    assert completeness(data).loc["Aland"].to_dict() == {
        "first_year": 1999,
        "last_year": 2000,
        "missing": 1,
        "ok": 1,
    }


def test_jump_sensitivity(raw: pd.DataFrame) -> None:
    counts = jump_sensitivity(raw, [0.2, 0.35], [0.3])
    assert counts.loc[(0.2, 0.3)].to_dict() == {"Aland": 1, "Bland": 1}
    assert counts.loc[(0.35, 0.3)].to_dict() == {"Aland": 1, "Bland": 0}


def test_yearly_signals(raw: pd.DataFrame) -> None:
    signals = yearly_signals(all_countries(raw, SOURCES))
    assert signals.loc[2000].to_dict() == {"share_jump": 0.5, "share_many_decimals": 0.5}
    assert signals.loc[1999].to_dict() == {"share_jump": 0, "share_many_decimals": 0}


def test_revision_summary_ignores_earlier_years(raw: pd.DataFrame) -> None:
    who = raw[["iso3", "year"]].assign(who_litres_pure_alcohol=[9.0, 2.1234567, 9.0, 3.0])
    summary = revision_summary(raw, who, since=2000)
    assert summary.loc["Aland", "mean_change"] == pytest.approx(0)
    assert summary.loc["Bland", "lowest_change"] == pytest.approx(-0.25)


def test_implied_alcohol_content(raw: pd.DataFrame) -> None:
    reference = pd.DataFrame(
        {"iso3": ["BBB"], "year": [2000], "beer_litres_per_head": [80.0], "adult_share": [0.8]}
    )
    implied = implied_alcohol_content(raw, reference)
    assert implied["implied_alcohol_content"].to_list() == [pytest.approx(0.04)]
