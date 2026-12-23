"""Summaries used by the notebooks."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import toeplitz

from beer_per_adult.clean import (
    REFERENCE_YEAR,
    add_missing_years,
    flag_jumps,
    flag_source_changes,
    yearly_log_change,
)

# Known changes of level that are not behaviour: in Germany, new territory and source
# (1991), then new calculation method (1993). See notebook 1.
KNOWN_STEPS = {"Germany": (1991, 1993)}

MOVING_AVERAGE_YEARS = 5
MIN_PHASE_YEARS = 5
# Below this difference, two values of the BIC do not separate two models.
BIC_TOLERANCE = 2.0
# Half of the 95% quantile of a chi-squared distribution with one degree of freedom.
LOG_LIKELIHOOD_MARGIN = 1.92
AR1_GRID = tuple(np.arange(0, 0.96, 0.05).round(2))
SIMULATION_GRID = AR1_GRID[::2]


def completeness(data: pd.DataFrame) -> pd.DataFrame:
    """Return, per country, the period covered and the number of rows per quality flag."""
    period = data.groupby("country")["year"].agg(first_year="min", last_year="max")
    flags = data.groupby(["country", "quality_flag"]).size().unstack(fill_value=0)
    return period.join(flags)


def jump_sensitivity(
    data: pd.DataFrame, log_thresholds: list[float], litres_thresholds: list[float]
) -> pd.DataFrame:
    """Count the jumps of each country for every pair of thresholds."""
    counts = {
        (log, litres): flag_jumps(data, log, litres).groupby(data["country"]).sum()
        for log in log_thresholds
        for litres in litres_thresholds
    }
    return pd.DataFrame(counts).T.rename_axis(["log_threshold", "litres_threshold"])


def all_countries(raw: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """Return yearly changes, jumps and sources for every country of the dataset."""
    data = add_missing_years(raw).merge(sources, how="left", on=["iso3", "year"])
    data["log_change"] = yearly_log_change(data)
    data["is_jump"] = flag_jumps(data)
    data["is_source_change"] = flag_source_changes(data)
    return data


def yearly_signals(world: pd.DataFrame) -> pd.DataFrame:
    """Return, per year, the share of countries with a jump and with more than 2 decimals."""
    present = world[world["litres_pure_alcohol"].notna()]
    return pd.DataFrame(
        {
            "share_jump": present.groupby("year")["is_jump"].mean(),
            "share_many_decimals": present["decimals"].gt(2).groupby(present["year"]).mean(),
        }
    )


def revision_summary(data: pd.DataFrame, who: pd.DataFrame, since: int) -> pd.DataFrame:
    """Compare the values analysed with those of the WHO API, from the year ``since``."""
    merged = data.merge(who, on=["iso3", "year"], validate="1:1")
    merged = merged[merged["year"] >= since]
    relative = merged["who_litres_pure_alcohol"] / merged["litres_pure_alcohol"] - 1
    grouped = relative.groupby(merged["country"])
    return pd.DataFrame(
        {
            "mean_change": grouped.mean(),
            "lowest_change": grouped.min(),
            "highest_change": grouped.max(),
        }
    )


def implied_alcohol_content(data: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Return the alcohol content that reconciles our series with national statistics.

    ``reference`` gives litres of beer per inhabitant and the share of adults. A stable
    result means that both series describe the same territory with the same conversion.
    """
    merged = reference.merge(data, on=["iso3", "year"], how="left", validate="1:1")
    litres_per_adult = merged["beer_litres_per_head"] / merged["adult_share"]
    merged["implied_alcohol_content"] = merged["litres_pure_alcohol"] / litres_per_adult
    return merged


def segment_ids(data: pd.DataFrame) -> pd.Series:
    """Number the parts of each series separated by a change of source or a known step."""
    known = pd.Series(False, index=data.index)
    for country, years in KNOWN_STEPS.items():
        known |= (data["country"] == country) & data["year"].isin(years)
    return (data["is_source_change"] | known).astype(int).groupby(data["country"]).cumsum()


def moving_average(data: pd.DataFrame, years: int = MOVING_AVERAGE_YEARS) -> pd.Series:
    """Return the centred moving average, never computed across a break of method."""
    groups = [data["country"], segment_ids(data)]
    return data.groupby(groups)["litres_pure_alcohol"].transform(
        lambda litres: litres.rolling(years, center=True).mean()
    )


def maxima_by_source(data: pd.DataFrame) -> pd.DataFrame:
    """Return the highest value of each country within each documented source."""
    known = data.dropna(subset=["litres_pure_alcohol"])
    rows = known.groupby(["country", "source"])["litres_pure_alcohol"].idxmax()
    columns = ["country", "source", "year", "litres_pure_alcohol"]
    return known.loc[rows, columns].sort_values(["country", "year"]).reset_index(drop=True)


@dataclass(frozen=True)
class TrendModel:
    """Continuous piecewise linear trend of the log values, with AR(1) or independent errors."""

    breaks: tuple[int, ...]
    rho: float
    log_likelihood: float
    bic: float
    break_ranges: tuple[tuple[int, int], ...]


def design_matrix(
    years: np.ndarray, breaks: tuple[int, ...], steps: tuple[int, ...] = ()
) -> np.ndarray:
    """Return the columns: level, slope, one step per known break, one slope change per break."""
    columns = [np.ones(len(years)), years - years[0]]
    columns += [(years >= step).astype(float) for step in steps]
    columns += [np.maximum(years - year, 0) for year in breaks]
    return np.column_stack(columns).astype(float)


def candidate_breaks(years: np.ndarray, number: int, min_years: int) -> list[tuple[int, ...]]:
    """List the sets of break years that leave at least ``min_years`` in every phase."""
    allowed = [int(year) for year in years[min_years - 1 : len(years) - min_years + 1]]
    return [
        breaks
        for breaks in combinations(allowed, number)
        if all(b - a >= min_years for a, b in zip(breaks, breaks[1:], strict=False))
    ]


def log_likelihoods(log_values: np.ndarray, designs: np.ndarray, rho: float) -> np.ndarray:
    """Return the maximised Gaussian log-likelihood of each design, for a given AR(1) rho."""
    n = len(log_values)
    weight = np.sqrt(1 - rho**2)
    y = np.append(weight * log_values[0], log_values[1:] - rho * log_values[:-1])
    x = np.concatenate([weight * designs[:, :1], designs[:, 1:] - rho * designs[:, :-1]], axis=1)
    q, _ = np.linalg.qr(x)
    fitted = np.einsum("cnp,n->cp", q, y)
    residual_sum = y @ y - (fitted**2).sum(axis=1)
    return -n / 2 * (np.log(2 * np.pi * residual_sum / n) + 1) + np.log(weight)


def fit_breaks(
    litres: pd.Series,
    number: int,
    steps: tuple[int, ...] = (),
    min_years: int = MIN_PHASE_YEARS,
    rhos: tuple[float, ...] = AR1_GRID,
) -> TrendModel:
    """Fit the best model with ``number`` breaks to yearly values indexed by year.

    The break ranges give every date whose best model is nearly as likely as the optimum.
    """
    years, log_values = litres.index.to_numpy(), np.log(litres.to_numpy())
    if (np.diff(years) != 1).any():
        raise ValueError("Years must be consecutive")
    candidates = candidate_breaks(years, number, min_years)
    if not candidates:
        raise ValueError(f"Series too short for {number} breaks")
    designs = np.stack([design_matrix(years, breaks, steps) for breaks in candidates])
    by_rho = np.stack([log_likelihoods(log_values, designs, rho) for rho in rhos])
    profile = by_rho.max(axis=0)
    best = int(profile.argmax())
    # Coefficients, break dates, variance and, if estimated, rho.
    parameters = designs.shape[2] + number + 1 + (len(rhos) > 1)
    plausible = np.array(candidates)[profile >= profile[best] - LOG_LIKELIHOOD_MARGIN]
    return TrendModel(
        breaks=candidates[best],
        rho=float(rhos[int(by_rho[:, best].argmax())]),
        log_likelihood=float(profile[best]),
        bic=float(-2 * profile[best] + parameters * np.log(len(years))),
        break_ranges=tuple((int(dates.min()), int(dates.max())) for dates in plausible.T),
    )


def compare_breaks(
    litres: pd.Series,
    max_breaks: int,
    steps: tuple[int, ...] = (),
    min_years: int = MIN_PHASE_YEARS,
    rhos: tuple[float, ...] = AR1_GRID,
) -> list[TrendModel]:
    """Return the best model for each number of breaks, from zero to ``max_breaks``."""
    return [fit_breaks(litres, m, steps, min_years, rhos) for m in range(max_breaks + 1)]


def select_model(models: list[TrendModel], tolerance: float = BIC_TOLERANCE) -> TrendModel:
    """Return the simplest model whose BIC is within ``tolerance`` of the lowest."""
    lowest = min(model.bic for model in models)
    return next(model for model in models if model.bic <= lowest + tolerance)


def fitted_trend(
    litres: pd.Series, model: TrendModel, steps: tuple[int, ...] = ()
) -> tuple[pd.Series, pd.DataFrame]:
    """Return the fitted values in litres and one row per phase, with its yearly rate.

    Confidence intervals account for AR(1) errors but take the break dates as known,
    so they are somewhat too narrow.
    """
    years = litres.index.to_numpy()
    design = design_matrix(years, model.breaks, steps)
    covariance = toeplitz(model.rho ** np.arange(len(years)))
    result = sm.GLS(np.log(litres.to_numpy()), design, sigma=covariance).fit()

    first_change = 2 + len(steps)
    contrasts = np.zeros((len(model.breaks) + 1, design.shape[1]))
    contrasts[:, 1] = 1
    for phase in range(1, len(contrasts)):
        contrasts[phase, first_change : first_change + phase] = 1
    test = result.t_test(contrasts)
    intervals = np.expm1(test.conf_int())

    bounds = [int(years[0]), *model.breaks, int(years[-1])]
    phases = pd.DataFrame(
        {
            "start": bounds[:-1],
            "end": bounds[1:],
            "yearly_rate": np.expm1(test.effect),
            "rate_low": intervals[:, 0],
            "rate_high": intervals[:, 1],
        }
    )
    return pd.Series(np.exp(result.fittedvalues), index=litres.index), phases


def simulate_ar1(trend: pd.Series, rho: float, sigma: float, rng: np.random.Generator) -> pd.Series:
    """Return ``trend`` (in litres) with simulated AR(1) errors on its logarithm."""
    noise = np.empty(len(trend))
    noise[0] = rng.normal(0, sigma / np.sqrt(1 - rho**2))
    for i in range(1, len(trend)):
        noise[i] = rho * noise[i - 1] + rng.normal(0, sigma)
    return trend * np.exp(noise)


def innovation_sigma(litres: pd.Series, trend: pd.Series, rho: float) -> float:
    """Return the standard deviation of the yearly shocks around ``trend``."""
    errors = np.log(litres.to_numpy() / trend.to_numpy())
    return float(np.std(errors[1:] - rho * errors[:-1]))


def detection_rate(
    trend: pd.Series,
    rho: float,
    sigma: float,
    max_breaks: int,
    steps: tuple[int, ...] = (),
    rhos: tuple[float, ...] = SIMULATION_GRID,
    simulations: int = 200,
    seed: int = 0,
) -> float:
    """Return the share of simulated series in which at least one break is selected.

    With a trend without break this is a false alarm rate; with a break, a power.
    """
    rng = np.random.default_rng(seed)
    found = 0
    for _ in range(simulations):
        series = simulate_ar1(trend, rho, sigma, rng)
        found += bool(select_model(compare_breaks(series, max_breaks, steps, rhos=rhos)).breaks)
    return found / simulations


def last_break_p_value(
    litres: pd.Series,
    number: int,
    steps: tuple[int, ...] = (),
    simulations: int = 200,
    seed: int = 0,
) -> float:
    """Test ``number`` breaks against one fewer, by parametric bootstrap.

    Series are simulated from the simpler model. The p-value is the share of them in which
    the additional break improves the likelihood at least as much as in the real series.
    """

    def gain(series: pd.Series) -> tuple[float, TrendModel]:
        simpler, larger = (
            fit_breaks(series, m, steps, rhos=SIMULATION_GRID) for m in (number - 1, number)
        )
        return larger.log_likelihood - simpler.log_likelihood, simpler

    observed, simpler = gain(litres)
    trend, _ = fitted_trend(litres, simpler, steps)
    sigma = innovation_sigma(litres, trend, simpler.rho)
    rng = np.random.default_rng(seed)
    exceed = sum(
        gain(simulate_ar1(trend, simpler.rho, sigma, rng))[0] >= observed
        for _ in range(simulations)
    )
    return (exceed + 1) / (simulations + 1)


@dataclass(frozen=True)
class Period:
    """A period analysed separately, with its known steps and its largest number of breaks."""

    start: int
    end: int
    max_breaks: int
    steps: tuple[int, ...] = ()


def periods_for(country: str) -> list[Period]:
    """Return the periods to analyse: before and after the change of source of 2000."""
    if country == "Czechia":
        # Undocumented before 1991; nine years are too few for a separate first period.
        return [Period(1991, 2022, max_breaks=2, steps=(2000,))]
    return [
        Period(1961, 1999, max_breaks=3, steps=KNOWN_STEPS.get(country, ())),
        Period(2000, 2022, max_breaks=2),
    ]


def country_series(
    data: pd.DataFrame, country: str, period: Period, column: str = "litres_pure_alcohol"
) -> pd.Series:
    """Return the yearly values of one country within ``period``, indexed by year."""
    rows = data[(data["country"] == country) & data["year"].between(period.start, period.end)]
    return rows.set_index("year")[column].dropna()


def phase_table(
    data: pd.DataFrame,
    countries: list[str],
    column: str = "litres_pure_alcohol",
    min_years: int = MIN_PHASE_YEARS,
    rhos: tuple[float, ...] = AR1_GRID,
    since: int = 0,
) -> pd.DataFrame:
    """Return the dated phases of each country and period, with their yearly rates."""
    tables = []
    for country in countries:
        for period in periods_for(country):
            if period.start < since:
                continue
            litres = country_series(data, country, period, column)
            models = compare_breaks(litres, period.max_breaks, period.steps, min_years, rhos)
            model = select_model(models)
            _, phases = fitted_trend(litres, model, period.steps)
            ranges = ["", *(f"{low}-{high}" for low, high in model.break_ranges)]
            phases.insert(0, "country", country)
            phases.insert(2, "start_range", ranges)
            tables.append(phases.assign(rho=model.rho))
    return pd.concat(tables, ignore_index=True)


def level_table(
    data: pd.DataFrame, countries: list[str], column: str = "litres_pure_alcohol"
) -> pd.DataFrame:
    """Return yearly values with one column per country, in the given order."""
    rows = data[data["country"].isin(countries)]
    return rows.pivot(index="year", columns="country", values=column)[countries]


def ratio_decomposition(ratio: pd.Series, break_year: int = REFERENCE_YEAR) -> pd.Series:
    """Split the log change of a ratio into before, across and after the change of source.

    Logs make the three parts add up. The share is that of the jump in the total change.
    """
    log = np.log(ratio.dropna())
    parts = {
        "before": log[break_year - 1] - log.iloc[0],
        "jump": log[break_year] - log[break_year - 1],
        "after": log.iloc[-1] - log[break_year],
    }
    total = log.iloc[-1] - log.iloc[0]
    return pd.Series({**parts, "total": total, "jump_share": parts["jump"] / total})


def ratio_trend(ratio: pd.Series, since: int = REFERENCE_YEAR) -> pd.Series:
    """Return the yearly rate of a ratio since a given year, with AR(1) errors."""
    recent = ratio.loc[since:].dropna()
    _, phases = fitted_trend(recent, fit_breaks(recent, 0))
    return phases.loc[0, ["yearly_rate", "rate_low", "rate_high"]].astype(float)


def log_dispersion(levels: pd.DataFrame) -> pd.Series:
    """Return the standard deviation of the logs, for years where every country has data."""
    return np.log(levels.dropna()).std(axis=1)


def absolute_gap(levels: pd.DataFrame) -> pd.Series:
    """Return the gap between the highest and the lowest country, in litres."""
    complete = levels.dropna()
    return complete.max(axis=1) - complete.min(axis=1)


def period_change(values: pd.Series, start: slice, end: slice) -> pd.Series:
    """Compare the means of two periods, so that no single year decides the result."""
    first, last = values.loc[start].mean(), values.loc[end].mean()
    return pd.Series({"start": first, "end": last, "change": last / first - 1})


def leave_one_out(levels: pd.DataFrame, start: slice, end: slice) -> pd.DataFrame:
    """Return the change in dispersion with all countries, then without each of them."""
    subsets = {"none": levels} | {name: levels.drop(columns=name) for name in levels}
    rows = {
        name: period_change(log_dispersion(subset), start, end) for name, subset in subsets.items()
    }
    return pd.DataFrame(rows).T.rename_axis("country_removed")


def base_index(levels: pd.DataFrame, first_year: int, last_year: int) -> pd.DataFrame:
    """Return the levels as an index, 100 being the mean from ``first_year`` to ``last_year``."""
    return 100 * levels / levels.loc[first_year:last_year].mean()
