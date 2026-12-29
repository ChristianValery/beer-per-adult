"""Study of all countries since 2000: trends of each country, and convergence between them.

The method was chosen before computing any measure of convergence.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from beer_per_adult.analysis import AR1_GRID
from beer_per_adult.clean import FLAG_OK, REFERENCE_YEAR
from beer_per_adult.world_map import EARLY, LATE, new_source_years

LAST_YEAR = 2022
YEARS_BETWEEN = (sum(LATE) - sum(EARLY)) / 2
# Share of false discoveries accepted among the trends called established.
FALSE_DISCOVERY_RATE = 0.05

RISE, FALL, UNCLEAR = "Established rise", "Established fall", "Not established"


def world_levels(data: pd.DataFrame, column: str = "litres_pure_alcohol") -> pd.DataFrame:
    """Return the yearly levels since 2000 of the countries that can be compared.

    A country is kept if its source stays the same, no year is missing and every value is
    positive: a zero has no logarithm and may mean that data are absent.
    """
    recent = data[data["year"].between(REFERENCE_YEAR, LAST_YEAR)]
    years = LAST_YEAR - REFERENCE_YEAR + 1
    kept = {
        country: rows.set_index("year")[column]
        for country, rows in recent.groupby("country")
        if new_source_years(rows).empty and (rows[column] > 0).sum() == years
    }
    return pd.DataFrame(kept).sort_index()


def without_doubtful(data: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Remove the countries with a suspect value or a jump after 2000."""
    recent = data[data["year"].between(REFERENCE_YEAR, LAST_YEAR)]
    jump = recent["is_jump"] & (recent["year"] > REFERENCE_YEAR)
    doubtful = recent.loc[jump | (recent["quality_flag"] != FLAG_OK), "country"]
    return levels.drop(columns=doubtful.unique(), errors="ignore")


def without_imputed(data: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Remove the countries whose source mentions imputed data since 2000."""
    recent = data[data["year"].between(REFERENCE_YEAR, LAST_YEAR)]
    imputed = recent.loc[recent["source"].str.contains("imputed", case=False, na=False), "country"]
    return levels.drop(columns=imputed.unique(), errors="ignore")


def remove_autocorrelation(
    series: np.ndarray, design: np.ndarray, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Transform the data so that AR(1) errors become independent (Prais-Winsten).

    The first year is kept: without it, the slope is unreliable when rho is close to 1.
    """
    weight = np.sqrt(1 - rho**2)
    y = np.column_stack([weight * series[:, 0], series[:, 1:] - rho * series[:, :-1]])
    x = np.vstack([weight * design[:1], design[1:] - rho * design[:-1]])
    return y, x


def profile_likelihood(series: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return, for each row of ``series``, the best AR(1) log-likelihood and its rho."""
    n = series.shape[1]
    values = []
    for rho in AR1_GRID:
        y, x = remove_autocorrelation(series, design, rho)
        q, _ = np.linalg.qr(x)
        residual_sum = (y**2).sum(axis=1) - ((y @ q) ** 2).sum(axis=1)
        values.append(-n / 2 * (np.log(2 * np.pi * residual_sum / n) + 1) + np.log(1 - rho**2) / 2)
    table = np.array(values)
    return table.max(axis=0), np.array(AR1_GRID)[table.argmax(axis=0)]


def trend_gain(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return how much a linear trend improves the likelihood, and rho without a trend."""
    years = np.arange(series.shape[1], dtype=float)
    flat = np.ones((len(years), 1))
    base, rho = profile_likelihood(series, flat)
    better, _ = profile_likelihood(series, np.column_stack([flat, years]))
    return better - base, rho


def simulate_flat(rho: float, years: int, simulations: int, rng: np.random.Generator) -> np.ndarray:
    """Return series without any trend, whose errors follow an AR(1) process."""
    noise = rng.normal(size=(simulations, years))
    noise[:, 0] /= np.sqrt(1 - rho**2)
    for i in range(1, years):
        noise[:, i] += rho * noise[:, i - 1]
    return noise


def trend_p_values(series: np.ndarray, simulations: int, seed: int = 0) -> np.ndarray:
    """Test a trend against none for each row, by parametric bootstrap as in notebook 2.

    The p-value is the share of series without a trend that seem to have one at least as
    clear. It depends only on rho, not on the size of the shocks, so countries with the same
    rho share their simulations.
    """
    gains, rhos = trend_gain(series)
    rng = np.random.default_rng(seed)
    p_values = np.empty(len(series))
    for rho in np.unique(rhos):
        simulated, _ = trend_gain(simulate_flat(rho, series.shape[1], simulations, rng))
        same = rhos == rho
        larger = (simulated[:, None] >= gains[same]).sum(axis=0)
        p_values[same] = (larger + 1) / (simulations + 1)
    return p_values


def country_trends(levels: pd.DataFrame, simulations: int = 19999) -> pd.DataFrame:
    """Return the yearly rate of each country and whether its trend is established.

    With so many tests, some trends would seem clear by chance: the Benjamini-Hochberg
    correction limits the share of such false discoveries. It looks at very small p-values,
    hence the number of simulations.
    """
    series = np.log(levels.to_numpy()).T
    _, rhos = profile_likelihood(series, trend_design(series.shape[1]))
    slopes = [trend_slope(row, rho) for row, rho in zip(series, rhos, strict=True)]
    table = pd.DataFrame(
        {
            "yearly_rate": np.expm1(slopes),
            "rho": rhos,
            "p_value": trend_p_values(series, simulations),
        },
        index=pd.Index(levels.columns, name="country"),
    )
    table["adjusted_p"] = multipletests(table["p_value"], method="fdr_bh")[1]
    established = table["adjusted_p"] <= FALSE_DISCOVERY_RATE
    direction = np.where(table["yearly_rate"] > 0, RISE, FALL)
    table["verdict"] = np.where(established, direction, UNCLEAR)
    return table


def trend_design(years: int) -> np.ndarray:
    """Return the columns of a linear trend: level and slope."""
    return np.column_stack([np.ones(years), np.arange(years, dtype=float)])


def trend_slope(log_values: np.ndarray, rho: float) -> float:
    """Return the slope of a linear trend with AR(1) errors of coefficient ``rho``."""
    y, x = remove_autocorrelation(log_values[None], trend_design(len(log_values)), rho)
    return float(np.linalg.lstsq(x, y[0], rcond=None)[0][1])


def period_means(levels: pd.DataFrame, period: tuple[int, int]) -> pd.Series:
    """Return the mean level of each country over a period."""
    return levels.loc[period[0] : period[1]].mean()


def dispersion_change(levels: np.ndarray, early: np.ndarray, late: np.ndarray) -> np.ndarray:
    """Return the change of the standard deviation between countries, from period to period.

    ``levels`` ends with the axes year and country. The standard deviation is computed each
    year, then averaged over each period.
    """
    yearly = levels.std(axis=-1, ddof=1)
    return yearly[..., late].mean(axis=-1) / yearly[..., early].mean(axis=-1) - 1


def dispersion_summary(
    levels: pd.DataFrame, simulations: int = 5000, seed: int = 0
) -> pd.DataFrame:
    """Return the change in dispersion, relative and in litres, with 95% intervals.

    The intervals come from drawing the countries at random, with replacement.
    """
    early = levels.index.to_series().between(*EARLY).to_numpy()
    late = levels.index.to_series().between(*LATE).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(levels.shape[1], size=(simulations, levels.shape[1]))
    rows = {}
    for name, table in {"relative (logs)": np.log(levels), "in litres": levels}.items():
        values = table.to_numpy()
        yearly = values.std(axis=1, ddof=1)
        drawn = dispersion_change(np.moveaxis(values[:, draws], 0, 1), early, late)
        low, high = np.quantile(drawn, [0.025, 0.975])
        rows[name] = {
            "countries": levels.shape[1],
            "early": yearly[early].mean(),
            "late": yearly[late].mean(),
            "change": dispersion_change(values, early, late),
            "change_low": low,
            "change_high": high,
        }
    return pd.DataFrame(rows).T.rename_axis("dispersion").astype({"countries": int})


def catch_up(levels: pd.DataFrame) -> pd.Series:
    """Relate the yearly growth of each country to the logarithm of its initial level.

    A negative slope means that countries starting low grew faster. Errors in the initial
    level alone can produce one, so it does not prove convergence. Robust errors (HC3).
    """
    initial = np.log(period_means(levels, EARLY))
    growth = (np.log(period_means(levels, LATE)) - initial) / YEARS_BETWEEN
    result = sm.OLS(growth, sm.add_constant(initial.rename("slope"))).fit(cov_type="HC3")
    low, high = result.conf_int().loc["slope"]
    return pd.Series(
        {
            "countries": len(initial),
            "slope": result.params["slope"],
            "slope_low": low,
            "slope_high": high,
            "r_squared": result.rsquared,
        }
    )
