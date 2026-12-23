"""Summaries used by the notebooks."""

import pandas as pd

from beer_per_adult.clean import (
    add_missing_years,
    flag_jumps,
    flag_source_changes,
    yearly_log_change,
)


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
