"""Tests of the comparison functions, on cases that can be checked by hand."""

import numpy as np
import pandas as pd
import pytest

from beer_per_adult.analysis import (
    absolute_gap,
    base_index,
    leave_one_out,
    level_table,
    log_dispersion,
    period_change,
    ratio_decomposition,
    ratio_trend,
)


def test_level_table_keeps_the_requested_order() -> None:
    data = pd.DataFrame(
        {
            "country": ["Aland", "Bland", "Cland"],
            "year": 2000,
            "litres_pure_alcohol": [1.0, 2.0, 3.0],
        }
    )
    table = level_table(data, ["Bland", "Aland"])
    assert list(table.columns) == ["Bland", "Aland"]
    assert table.loc[2000].to_list() == [2.0, 1.0]


def test_ratio_decomposition_adds_up() -> None:
    # Halved before, across and after the break: one third each, in logs.
    ratio = pd.Series([16.0, 8.0, 4.0, 2.0], index=[1998, 1999, 2000, 2001])
    parts = ratio_decomposition(ratio)
    assert parts[["before", "jump", "after"]].to_list() == pytest.approx([-np.log(2)] * 3)
    assert parts["total"] == pytest.approx(-np.log(8))
    assert parts["jump_share"] == pytest.approx(1 / 3)


def test_ratio_decomposition_starts_at_the_first_value() -> None:
    ratio = pd.Series([np.nan, 8.0, 4.0, 2.0], index=[1998, 1999, 2000, 2001])
    assert ratio_decomposition(ratio)["before"] == 0


def test_ratio_trend_ignores_earlier_years() -> None:
    years = np.arange(1990, 2023)
    noise = np.random.default_rng(0).normal(0, 0.01, len(years))
    ratio = pd.Series(3 * np.exp(-0.02 * (years - 2000) + noise), index=years)
    ratio.loc[:1999] *= 5
    trend = ratio_trend(ratio)
    assert trend["yearly_rate"] == pytest.approx(np.expm1(-0.02), abs=0.002)
    assert trend["rate_low"] < trend["yearly_rate"] < trend["rate_high"]


def test_dispersion_is_relative_and_gap_is_absolute() -> None:
    levels = pd.DataFrame({"A": [1.0, 10.0], "B": [2.0, 20.0]}, index=[2000, 2001])
    assert log_dispersion(levels).to_list() == pytest.approx([np.log(2) / np.sqrt(2)] * 2)
    assert absolute_gap(levels).to_list() == [1.0, 10.0]


def test_years_with_a_missing_country_are_excluded() -> None:
    levels = pd.DataFrame({"A": [1.0, 1.0], "B": [np.nan, 2.0]}, index=[1990, 1991])
    assert log_dispersion(levels).index.to_list() == [1991]
    assert absolute_gap(levels).index.to_list() == [1991]


def test_period_change() -> None:
    values = pd.Series([1.0, 3.0, 9.0, 1.0], index=[2000, 2001, 2002, 2003])
    assert period_change(values, slice(2000, 2001), slice(2003, 2003)).to_list() == [2.0, 1.0, -0.5]


def test_leave_one_out() -> None:
    # Only C moves: from four to two times A, and from two to one time B.
    levels = pd.DataFrame({"A": [1.0, 1.0], "B": [2.0, 2.0], "C": [4.0, 2.0]}, index=[2000, 2001])
    table = leave_one_out(levels, slice(2000, 2000), slice(2001, 2001))
    assert table.index.to_list() == ["none", "A", "B", "C"]
    assert table.loc[["A", "B", "C"], "change"].to_list() == pytest.approx([-1, -0.5, 0])


def test_base_index() -> None:
    levels = pd.DataFrame({"A": [1.0, 3.0, 4.0]}, index=[2000, 2001, 2002])
    assert base_index(levels, 2000, 2001)["A"].to_list() == [50.0, 150.0, 200.0]
