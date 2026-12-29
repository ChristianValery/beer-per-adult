"""Tests of the world study, on fictitious countries."""

import numpy as np
import pandas as pd
import pytest

from beer_per_adult.clean import FLAG_OK
from beer_per_adult.world import (
    FALL,
    RISE,
    UNCLEAR,
    YEARS_BETWEEN,
    catch_up,
    country_trends,
    dispersion_summary,
    simulate_flat,
    trend_p_values,
    trend_slope,
    without_doubtful,
    without_imputed,
    world_levels,
)

YEARS = range(2000, 2023)


def rows(country: str, value: float = 1.0, source: str = "Industry") -> pd.DataFrame:
    """Return the cleaned rows of a country whose level never changes."""
    return pd.DataFrame(
        {
            "country": country,
            "year": YEARS,
            "litres_pure_alcohol": value,
            "source": source,
            "is_jump": False,
            "quality_flag": FLAG_OK,
        }
    )


def test_only_comparable_countries_are_kept() -> None:
    zero, missing, new_source = rows("Zero"), rows("Missing").iloc[1:], rows("New source")
    zero.loc[3, "litres_pure_alcohol"] = 0
    new_source.loc[10:, "source"] = "Other"
    data = pd.concat([rows("Kept"), zero, missing, new_source], ignore_index=True)
    assert list(world_levels(data).columns) == ["Kept"]


def test_doubtful_and_imputed_countries_can_be_removed() -> None:
    jump, first_year, suspect = rows("Jump"), rows("First year"), rows("Suspect")
    jump.loc[5, "is_jump"] = True
    first_year.loc[0, "is_jump"] = True
    suspect.loc[5, "quality_flag"] = "suspect"
    imputed = rows("Imputed", source="FAO, imputed data")
    data = pd.concat([jump, first_year, suspect, imputed], ignore_index=True)
    levels = world_levels(data)
    assert list(without_doubtful(data, levels).columns) == ["First year", "Imputed"]
    assert list(without_imputed(data, levels).columns) == ["First year", "Jump", "Suspect"]


def test_false_alarms_are_close_to_five_percent() -> None:
    series = simulate_flat(0.5, len(YEARS), 1000, np.random.default_rng(1))
    assert (trend_p_values(series, 999) <= 0.05).mean() == pytest.approx(0.05, abs=0.025)


def test_clear_trends_are_established_and_noise_is_not() -> None:
    noise = simulate_flat(0.0, len(YEARS), 3, np.random.default_rng(2)) / 50
    time = np.arange(len(YEARS))
    logs = {"Up": 0.04 * time + noise[0], "Down": -0.04 * time + noise[1], "Flat": noise[2]}
    trends = country_trends(np.exp(pd.DataFrame(logs, index=YEARS)), simulations=999)
    assert trends["verdict"].to_dict() == {"Up": RISE, "Down": FALL, "Flat": UNCLEAR}
    assert trends.loc["Up", "yearly_rate"] == pytest.approx(np.expm1(0.04), abs=0.002)


def test_slope_uses_the_first_year_when_autocorrelation_is_strong() -> None:
    level = np.array([0.0] + [1.0] * 22)
    assert trend_slope(level, 0.95) == pytest.approx(1 / 22, abs=0.02)
    assert trend_slope(0.03 * np.arange(23), 0.95) == pytest.approx(0.03)


def test_dispersion_that_halves() -> None:
    start = np.linspace(-1, 1, 30)
    weight = np.where(np.array(YEARS) < 2010, 1, 0.5)
    levels = pd.DataFrame(np.exp(np.outer(weight, start)), index=YEARS)
    relative = dispersion_summary(levels, simulations=200).loc["relative (logs)"]
    assert relative["change"] == pytest.approx(-0.5)
    assert relative["change_low"] == pytest.approx(-0.5)


def test_same_growth_everywhere_is_neither_convergence_nor_catching_up() -> None:
    levels = pd.DataFrame(
        np.outer(np.exp(0.01 * np.arange(len(YEARS))), [0.5, 1, 2, 4, 5]), index=YEARS
    )
    assert dispersion_summary(levels, 200).loc["relative (logs)", "change"] == pytest.approx(0)
    assert catch_up(levels)["slope"] == pytest.approx(0, abs=1e-9)


def test_catching_up_has_a_negative_slope() -> None:
    initial = np.array([0.5, 1, 2, 4, 5])
    late = initial * np.exp(-0.02 * YEARS_BETWEEN * np.log(initial))
    values = [initial if year < 2010 else late for year in YEARS]
    assert catch_up(pd.DataFrame(values, index=YEARS))["slope"] == pytest.approx(-0.02)
