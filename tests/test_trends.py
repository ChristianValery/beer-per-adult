"""Tests of the trend and break functions, on fictitious series with known breaks."""

import numpy as np
import pandas as pd
import pytest

from beer_per_adult.analysis import (
    TrendModel,
    candidate_breaks,
    compare_breaks,
    detection_rate,
    fit_breaks,
    fitted_trend,
    last_break_p_value,
    log_likelihoods,
    maxima_by_source,
    moving_average,
    periods_for,
    phase_table,
    select_model,
    simulate_ar1,
)

YEARS = np.arange(1961, 2000)


def trend(rates: list[float], breaks: list[int], start: float = 2.0) -> pd.Series:
    """Return a noiseless series whose yearly log growth changes at ``breaks``."""
    log = np.full(len(YEARS), np.log(start)) + rates[0] * (YEARS - YEARS[0])
    for before, after, year in zip(rates, rates[1:], breaks, strict=False):
        log += (after - before) * np.maximum(YEARS - year, 0)
    return pd.Series(np.exp(log), index=YEARS)


def noisy(series: pd.Series, rho: float = 0.0, sigma: float = 0.02, seed: int = 1) -> pd.Series:
    return simulate_ar1(series, rho, sigma, np.random.default_rng(seed))


def test_known_breaks_and_rates_are_recovered() -> None:
    litres = noisy(trend([0.05, -0.04, 0.03], [1973, 1986]))
    model = select_model(compare_breaks(litres, max_breaks=3))
    assert model.breaks == pytest.approx((1973, 1986), abs=1)
    for (low, high), year in zip(model.break_ranges, (1973, 1986), strict=True):
        assert low <= year <= high
    _, phases = fitted_trend(litres, model)
    assert np.log1p(phases["yearly_rate"]).to_list() == pytest.approx([0.05, -0.04, 0.03], abs=0.01)
    assert (phases["rate_low"] < phases["yearly_rate"]).all()
    assert (phases["yearly_rate"] < phases["rate_high"]).all()
    assert phases[["start", "end"]].to_numpy().tolist() == [
        [1961, model.breaks[0]],
        [model.breaks[0], model.breaks[1]],
        [model.breaks[1], 1999],
    ]


def test_known_step_is_not_counted_as_a_break() -> None:
    stepped = trend([-0.01], [])
    stepped[stepped.index >= 1985] *= 0.7
    options = {
        "rho": 0.0,
        "sigma": 0.005,
        "max_breaks": 2,
        "rhos": (0.0,),
        "simulations": 40,
    }
    assert detection_rate(stepped, **options) == 1
    assert detection_rate(stepped, steps=(1985,), **options) <= 0.1


def test_bootstrap_separates_real_and_absent_breaks() -> None:
    real = noisy(trend([0.05, -0.05], [1980]), rho=0.5, sigma=0.04)
    absent = noisy(trend([0.02], []), rho=0.5, sigma=0.04)
    assert last_break_p_value(real, 1, simulations=60) < 0.05
    assert last_break_p_value(absent, 1, simulations=60) > 0.1


def test_periods_split_at_the_change_of_source() -> None:
    assert [(p.start, p.end) for p in periods_for("Cameroon")] == [(1961, 1999), (2000, 2022)]
    assert periods_for("Germany")[0].steps == (1991, 1993)
    assert periods_for("Czechia")[0].start == 1991


def test_phase_table_has_one_row_per_phase() -> None:
    first = noisy(trend([0.05, -0.05], [1980]))
    second = pd.Series(3.0 * np.exp(-0.02 * np.arange(23)), index=np.arange(2000, 2023))
    values = pd.concat([first, noisy(second)])
    data = pd.DataFrame(
        {"country": "Aland", "year": values.index, "litres_pure_alcohol": values.to_numpy()}
    )
    phases = phase_table(data, ["Aland"])
    assert phases["start"].iloc[[0, -1]].to_list() == [1961, 2000]
    assert phases["yearly_rate"].iloc[-1] == pytest.approx(-0.02, abs=0.005)
    assert set(phase_table(data, ["Aland"], since=2000)["start"]) == {2000}


def test_ar1_errors_reduce_false_breaks() -> None:
    flat = trend([0.0], [])
    naive = detection_rate(flat, 0.7, 0.05, max_breaks=2, rhos=(0.0,), simulations=60)
    robust = detection_rate(flat, 0.7, 0.05, max_breaks=2, simulations=60)
    assert robust < 0.3 < naive


def test_log_likelihood_matches_the_exact_gaussian_density() -> None:
    from scipy.linalg import toeplitz
    from scipy.stats import multivariate_normal

    rho, y = 0.6, np.log(noisy(trend([0.02], []), rho=0.6)).to_numpy()
    x = np.column_stack([np.ones(len(YEARS)), YEARS - YEARS[0]]).astype(float)
    correlation = toeplitz(rho ** np.arange(len(y))) / (1 - rho**2)
    inverse = np.linalg.inv(correlation)
    beta = np.linalg.solve(x.T @ inverse @ x, x.T @ inverse @ y)
    error = y - x @ beta
    variance = error @ inverse @ error / len(y)
    expected = multivariate_normal(cov=variance * correlation).logpdf(error)
    assert log_likelihoods(y, x[None], rho)[0] == pytest.approx(expected)


def test_phases_have_a_minimum_length() -> None:
    years = np.arange(2000, 2012)
    assert candidate_breaks(years, 0, 5) == [()]
    assert candidate_breaks(years, 1, 5) == [(2004,), (2005,), (2006,), (2007,)]
    assert candidate_breaks(years, 2, 5) == []


def test_simplest_of_close_models_is_selected() -> None:
    def model(breaks: tuple[int, ...], bic: float) -> TrendModel:
        return TrendModel(breaks, 0.0, 0.0, bic, ())

    close = [model((), -10.0), model((1980,), -11.9)]
    distant = [model((), -10.0), model((1980,), -12.1)]
    assert select_model(close).breaks == ()
    assert select_model(distant).breaks == (1980,)


def test_gaps_are_rejected() -> None:
    with pytest.raises(ValueError, match="consecutive"):
        fit_breaks(trend([0.0], []).drop(1980), 0)


@pytest.fixture
def two_sources() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": "Aland",
            "year": range(2000, 2006),
            "litres_pure_alcohol": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            "source": ["Old"] * 3 + ["New"] * 3,
            "is_source_change": [False, False, False, True, False, False],
        }
    )


def test_moving_average_does_not_cross_sources(two_sources: pd.DataFrame) -> None:
    average = moving_average(two_sources, years=3)
    assert average.dropna().to_dict() == {1: 2.0, 4: 11.0}


def test_moving_average_does_not_cross_known_steps(two_sources: pd.DataFrame) -> None:
    german = two_sources.assign(country="Germany", year=range(1988, 1994), is_source_change=False)
    # Segments: 1988-1990, 1991-1992, 1993.
    assert moving_average(german, years=3).dropna().to_dict() == {1: 2.0}


def test_maxima_are_given_by_source(two_sources: pd.DataFrame) -> None:
    maxima = maxima_by_source(two_sources)
    assert maxima[["source", "year"]].to_numpy().tolist() == [["Old", 2002], ["New", 2005]]
