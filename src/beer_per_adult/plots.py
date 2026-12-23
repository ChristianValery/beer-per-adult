"""Figures. Every figure states its unit and its source."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from beer_per_adult.analysis import (
    compare_breaks,
    country_series,
    fitted_trend,
    moving_average,
    periods_for,
    select_model,
)

INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# One colour per country, the same in every figure. Grey: used only to study quality.
COUNTRY_COLORS = {
    "Cameroon": "#257de0",
    "Germany": "#f47230",
    "Belgium": "#00b894",
    "Czechia": "#f2a600",
    "France": "#ee7fac",
    "Nigeria": "#008a17",
    "Gabon": "#6a4ce2",
    "Namibia": SECONDARY,
    "South Africa": SECONDARY,
}

UNIT = "Litres of pure alcohol per adult (15+)"
SOURCE = "Source: WHO, Global Health Observatory (2026), via Our World in Data."


def style_axes(ax: Axes) -> None:
    """Apply a light grid and remove the frame."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY, length=0, labelsize=9)


def add_source(fig: Figure, text: str = SOURCE) -> None:
    """Write the source below the figure."""
    fig.supxlabel(text, x=0.01, ha="left", fontsize=8, color=SECONDARY)


def plot_quality(data: pd.DataFrame) -> Figure:
    """Draw one panel per country, with suspect values, jumps and source changes."""
    countries = [country for country in COUNTRY_COLORS if country in set(data["country"])]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.08, hspace=0.25, wspace=0.08)
    for ax, country in zip(axes.flat, countries, strict=True):
        draw_quality_panel(ax, data[data["country"] == country], COUNTRY_COLORS[country])
        ax.set_title(country, loc="left", fontsize=11, color=INK)
    axes.flat[0].set_ylim(bottom=0)
    handles = [
        Line2D([], [], color=SECONDARY, linestyle=":", label="Documented change of source"),
        Line2D([], [], **MARKERS["jump"], label="Jump (both thresholds)"),
        Line2D([], [], **MARKERS["suspect"], label="Zero or near-zero value"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 0.965),
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Recorded beer consumption: data quality signals", x=0.01, y=0.985, ha="left", color=INK
    )
    fig.supylabel(UNIT, fontsize=9, color=SECONDARY)
    add_source(fig)
    return fig


MARKERS = {
    "jump": {"marker": "D", "linestyle": "", "color": INK, "markersize": 5},
    "suspect": {
        "marker": "o",
        "linestyle": "",
        "markerfacecolor": "white",
        "markeredgecolor": INK,
        "markersize": 4,
    },
}


def draw_quality_panel(ax: Axes, series: pd.DataFrame, color: str) -> None:
    """Draw one country; a missing year leaves a gap in the line."""
    style_axes(ax)
    for year in series.loc[series["is_source_change"], "year"]:
        ax.axvline(year - 0.5, color=SECONDARY, linestyle=":", linewidth=1.2)
    ax.plot(series["year"], series["litres_pure_alcohol"], color=color, linewidth=2)
    suspect = series["quality_flag"].isin(["suspect_zero", "suspect_near_zero"])
    for name, rows in {"suspect": series[suspect], "jump": series[series["is_jump"]]}.items():
        ax.plot(rows["year"], rows["litres_pure_alcohol"], clip_on=False, **MARKERS[name])


def plot_yearly_signals(signals: pd.DataFrame) -> Figure:
    """Draw the yearly share of countries with a jump and with more than two decimals."""
    titles = {
        "share_jump": "Countries whose value jumps from the previous year",
        "share_many_decimals": "Countries whose value has more than two decimals",
    }
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for ax, (column, title) in zip(axes, titles.items(), strict=True):
        style_axes(ax)
        colors = ["#257de0" if year == 2000 else AXIS for year in signals.index]
        ax.bar(signals.index, signals[column], color=colors, width=0.8)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.annotate(
            f"2000: {signals.loc[2000, column]:.0%}",
            (2000, signals.loc[2000, column]),
            xytext=(-6, -2),
            textcoords="offset points",
            ha="right",
            va="top",
            color=INK,
        )
    fig.supylabel("Share of all countries with data", fontsize=9, color=SECONDARY)
    add_source(fig)
    return fig


def plot_implied_content(implied: pd.DataFrame, source: str) -> Figure:
    """Draw the alcohol content that reconciles our series with national statistics."""
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    style_axes(ax)
    for country, series in implied.groupby("country"):
        color = COUNTRY_COLORS[country]
        ax.plot(series["year"], series["implied_alcohol_content"], "o-", color=color, linewidth=2)
        last = series.iloc[-1]
        ax.annotate(
            country,
            (last["year"], last["implied_alcohol_content"]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    ax.axvline(1990.5, color=SECONDARY, linestyle=":", linewidth=1.2)
    ax.annotate("1990 | 1991", (1990.5, 0.002), ha="center", fontsize=9, color=SECONDARY)
    ax.set_ylim(0, 0.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Implied alcohol content (% vol.)", fontsize=9, color=SECONDARY)
    ax.set_title(
        "Alcohol content that reconciles the WHO series with national beer statistics",
        loc="left",
        fontsize=11,
        color=INK,
    )
    add_source(fig, source)
    return fig


def draw_trend_panel(ax: Axes, data: pd.DataFrame, country: str) -> None:
    """Draw yearly values, moving average and fitted trend, separately for each period."""
    style_axes(ax)
    color = COUNTRY_COLORS[country]
    series = data[data["country"] == country]
    for year in series.loc[series["is_source_change"], "year"]:
        ax.axvline(year - 0.5, color=SECONDARY, linestyle=":", linewidth=1.2)
    ax.plot(
        series["year"], series["litres_pure_alcohol"], "o", color=color, markersize=4, alpha=0.6
    )
    ax.plot(series["year"], moving_average(series), color=color, linewidth=2)
    for period in periods_for(country):
        litres = country_series(series, country, period)
        model = select_model(compare_breaks(litres, period.max_breaks, period.steps))
        trend, _ = fitted_trend(litres, model, period.steps)
        ax.plot(trend.index, trend, color=INK, linewidth=1.2, linestyle="--")
        for year, (low, high) in zip(model.breaks, model.break_ranges, strict=True):
            ax.axvspan(low - 0.5, high + 0.5, color=GRID, zorder=0, linewidth=0)
            ax.annotate(
                str(year),
                (year, 0.02),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=9,
                color=INK,
            )
    ax.set_ylim(0, series["litres_pure_alcohol"].max() * 1.08)


def plot_trends(data: pd.DataFrame, countries: list[str], share_y: bool = False) -> Figure:
    """Draw one trend panel per country."""
    columns = min(len(countries), 2)
    rows = -(-len(countries) // columns)
    size = (10, 5) if len(countries) == 1 else (11, 3.6 * rows + 1)
    fig, axes = plt.subplots(rows, columns, figsize=size, sharey=share_y, squeeze=False)
    fig.subplots_adjust(
        left=0.08, right=0.99, top=1 - 0.95 / size[1], bottom=0.65 / size[1], hspace=0.3
    )
    for ax, country in zip(axes.flat, countries, strict=True):
        draw_trend_panel(ax, data, country)
        if len(countries) > 1:
            ax.set_title(country, loc="left", fontsize=11, color=INK)
    line = COUNTRY_COLORS[countries[0]] if len(countries) == 1 else SECONDARY
    handles = [
        Line2D([], [], marker="o", linestyle="", color=line, markersize=4, label="Yearly value"),
        Line2D([], [], color=line, linewidth=2, label="5-year moving average"),
        Line2D([], [], color=INK, linewidth=1.2, linestyle="--", label="Fitted trend"),
        Patch(color=GRID, label="Break and plausible dates"),
        Line2D([], [], color=SECONDARY, linestyle=":", label="Change of source"),
    ]
    title = "Recorded beer consumption"
    if len(countries) == 1:
        title += f": {countries[0]}"
    fig.suptitle(title, x=0.01, y=1 - 0.1 / size[1], ha="left", color=INK)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1 - 0.38 / size[1]),
        ncols=5,
        frameon=False,
        fontsize=9,
    )
    fig.supylabel(UNIT, fontsize=9, color=SECONDARY)
    add_source(fig)
    return fig
