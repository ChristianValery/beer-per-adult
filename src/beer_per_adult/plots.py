"""Figures. Every figure states its unit and its source.

Usage, to save the figures of the README: python -m beer_per_adult.plots
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as Outline
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter, ScalarFormatter

from beer_per_adult.analysis import (
    compare_breaks,
    country_series,
    fitted_trend,
    level_table,
    moving_average,
    periods_for,
    select_model,
)
from beer_per_adult.clean import MAIN_COUNTRIES, clean, load_raw, load_sources
from beer_per_adult.shapes import load_shapes
from beer_per_adult.style import COUNTRY_COLORS, SECONDARY, SOURCE, UNIT
from beer_per_adult.world import FALL, RISE, UNCLEAR, YEARS_BETWEEN, period_means
from beer_per_adult.world_map import (
    CHANGE_COLORS,
    EARLY,
    LATE,
    SPECIAL_COLORS,
    add_values,
    change_map,
)

DOCS = Path(__file__).resolve().parents[2] / "docs"

INK, GRID, AXIS = "#191919", "#e7e7e7", "#c2c2c2"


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


SOURCE_BREAK = 1999.5


def draw_line(
    ax: Axes, series: pd.Series, color: str, label: str = "", linestyle: str = "-"
) -> None:
    """Draw a series interrupted between 1999 and 2000, with its name at the right end."""
    for part in (series.loc[:1999], series.loc[2000:]):
        ax.plot(part.index, part, color=color, linewidth=2, linestyle=linestyle)
    last = series.dropna()
    ax.annotate(
        label,
        (last.index[-1], last.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=INK,
    )


def comparison_axes(titles: list[str], share_y: bool = False) -> tuple[Figure, list[Axes]]:
    """Create side-by-side panels that mark the change of source of 2000."""
    fig, axes = plt.subplots(
        1, len(titles), figsize=(12, 4.8), sharey=share_y, squeeze=False, layout="constrained"
    )
    for ax, title in zip(axes.flat, titles, strict=True):
        style_axes(ax)
        ax.axvline(SOURCE_BREAK, color=SECONDARY, linestyle=":", linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    add_source(fig, f"{SOURCE} Dotted line: change of source.")
    return fig, list(axes.flat)


def plot_levels(groups: dict[str, pd.DataFrame]) -> Figure:
    """Draw the levels of each group of countries on a common scale."""
    fig, axes = comparison_axes(list(groups), share_y=True)
    for ax, levels in zip(axes, groups.values(), strict=True):
        for country in levels:
            draw_line(ax, levels[country], COUNTRY_COLORS[country], country)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel(UNIT, fontsize=9, color=SECONDARY)
    return fig


def plot_ratios(levels: pd.DataFrame, reference: str) -> Figure:
    """Draw the ratio of each country to ``reference``, on a logarithmic scale."""
    others = [country for country in levels if country != reference]
    fig, (ax,) = comparison_axes([f"Recorded beer consumption relative to {reference}"])
    for country in others:
        ratio = levels[country] / levels[reference]
        draw_line(ax, ratio, COUNTRY_COLORS[country], f"{country} / {reference}")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(1, 25)
    ax.set_ylabel("Ratio (logarithmic scale; 1 = same level)", fontsize=9, color=SECONDARY)
    return fig


def plot_dispersion(dispersions: dict[str, pd.Series], gap: pd.Series) -> Figure:
    """Draw relative dispersion for several groups, and the absolute gap of the main one."""
    titles = ["Relative dispersion", "Gap between highest and lowest main country"]
    fig, (left, right) = comparison_axes(titles)
    for (label, series), linestyle in zip(dispersions.items(), ("-", "--"), strict=True):
        draw_line(left, series, INK, label, linestyle)
    draw_line(right, gap, INK)
    left.set_xlim(right=2040)  # room for the labels
    left.set_xticks(range(1970, 2021, 10))
    left.set_ylabel("Standard deviation of logs", fontsize=9, color=SECONDARY)
    right.set_ylabel(UNIT, fontsize=9, color=SECONDARY)
    for ax in (left, right):
        ax.set_ylim(bottom=0)
    return fig


def plot_indices(indices: dict[str, pd.DataFrame]) -> Figure:
    """Draw one panel per base period; each panel stays within one source period."""
    fig, axes = plt.subplots(1, len(indices), figsize=(12, 4.8), layout="constrained")
    for ax, (title, table) in zip(axes, indices.items(), strict=True):
        style_axes(ax)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.axhline(100, color=AXIS, linewidth=1)
        for country in table:
            draw_line(ax, table[country], COUNTRY_COLORS[country], country)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Index of litres of pure alcohol per adult", fontsize=9, color=SECONDARY)
    add_source(fig)
    return fig


VERDICT_COLORS = {
    RISE: CHANGE_COLORS["Up by more than 2"],
    FALL: CHANGE_COLORS["Down by 1 to 2"],
    UNCLEAR: SPECIAL_COLORS["Source changed after 2000"],
}


def plot_country_rates(trends: pd.DataFrame) -> Figure:
    """Draw the yearly rate of every country, and name the established trends."""
    ordered = trends.sort_values("yearly_rate").assign(rank=range(len(trends)))
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    style_axes(ax)
    ax.axhline(0, color=INK, linewidth=0.8)
    for verdict, color in VERDICT_COLORS.items():
        rows = ordered[ordered["verdict"] == verdict]
        label = f"{verdict} ({len(rows)})"
        if verdict != UNCLEAR:
            label += ": " + ", ".join(rows.index)
        ax.scatter(rows["rank"], rows["yearly_rate"], s=22, color=color, label=label, zorder=3)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([])
    ax.set_xlabel("Countries, from the fastest fall to the fastest rise", color=SECONDARY)
    ax.set_title(
        "Average yearly rate of recorded beer consumption per adult, 2000-2022",
        loc="left",
        fontsize=11,
        color=INK,
    )
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    add_source(fig)
    return fig


def plot_world_dispersion(levels: pd.DataFrame) -> Figure:
    """Draw the standard deviation between countries each year, relative and in litres."""
    panels = {
        "Relative: standard deviation of the logs": np.log(levels).std(axis=1),
        "Absolute: standard deviation in litres of pure alcohol": levels.std(axis=1),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, (title, values) in zip(axes, panels.items(), strict=True):
        style_axes(ax)
        for first, last in (EARLY, LATE):
            ax.axvspan(first - 0.5, last + 0.5, color=GRID, alpha=0.6, linewidth=0)
        ax.plot(values.index, values, color=INK, linewidth=2)
        ax.set_ylim(0, values.max() * 1.15)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.suptitle(
        f"Dispersion between {levels.shape[1]} countries (the two periods compared are shaded)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    add_source(fig)
    return fig


def plot_catch_up(levels: pd.DataFrame, slope: float) -> Figure:
    """Draw the growth of each country against its initial level, with the fitted line."""
    initial = period_means(levels, EARLY)
    growth = np.log(period_means(levels, LATE) / initial) / YEARS_BETWEEN
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    style_axes(ax)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.scatter(initial, growth, s=18, color=VERDICT_COLORS[UNCLEAR], zorder=2)
    line = np.geomspace(initial.min(), initial.max(), 50)
    center = np.log(initial).mean()
    ax.plot(line, growth.mean() + slope * (np.log(line) - center), color=INK, linewidth=2)
    for country in MAIN_COUNTRIES:
        point = (initial[country], growth[country])
        ax.scatter(*point, s=45, color=COUNTRY_COLORS[country], zorder=4)
        side = 6 if country == "Germany" else -12
        ax.annotate(country, point, xytext=(6, side), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"Mean level in 2000-2004: {UNIT[0].lower()}{UNIT[1:]}, log scale")
    ax.set_ylabel("Yearly growth until 2018-2022 (log difference)")
    ax.set_title("Do countries starting low grow faster?", loc="left", fontsize=11, color=INK)
    add_source(fig)
    return fig


def plot_robustness(summary: pd.DataFrame) -> Figure:
    """Draw the change in dispersion and its interval for each version of the analysis."""
    measures = list(summary.index.unique("dispersion"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, measure in zip(axes, measures, strict=True):
        rows = summary.xs(measure, level="dispersion").iloc[::-1]
        style_axes(ax)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.hlines(rows.index, rows["change_low"], rows["change_high"], color=INK, linewidth=2)
        ax.scatter(rows["change"], rows.index, color=INK, s=40, zorder=3)
        ax.margins(y=0.15)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f"Dispersion {measure}", loc="left", fontsize=10, color=INK)
    fig.suptitle(
        "Change in dispersion between 2000-2004 and 2018-2022, with 95% intervals",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    add_source(fig)
    return fig


def equal_earth(points: list[list[float]]) -> np.ndarray:
    """Project longitudes and latitudes with Equal Earth, which respects areas.

    Formula of Savric, Patterson and Jenny (2018), also used by the map of the application.
    """
    longitude, latitude = np.radians(np.array(points)).T
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(latitude))
    slope = a1 + 3 * a2 * t**2 + t**6 * (7 * a3 + 9 * a4 * t**2)
    x = 2 * np.sqrt(3) * longitude * np.cos(t) / (3 * slope)
    return np.column_stack([x, t * (a1 + a2 * t**2 + t**6 * (a3 + a4 * t**2))])


def plot_change_map(changes: pd.DataFrame, shapes: dict) -> Figure:
    """Draw the change since 2000 of every country, with the classes of the application."""
    colors = CHANGE_COLORS | SPECIAL_COLORS
    fig, ax = plt.subplots(figsize=(12, 6.6), layout="constrained")
    for feature in add_values(shapes, changes):
        for polygon in feature["geometry"]["coordinates"]:
            outline = Outline.make_compound_path(
                *(Outline(equal_earth(ring), closed=True) for ring in polygon)
            )
            color = colors[feature["Class"]]
            ax.add_patch(PathPatch(outline, facecolor=color, edgecolor="white", linewidth=0.3))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    ax.set_title(
        "Change in recorded beer consumption since 2000\n"
        "Mean of 2018-2022 minus mean of 2000-2004, in litres of pure alcohol per adult (15+)",
        loc="left",
        fontsize=11,
        color=INK,
    )
    handles = [Patch(facecolor=color, label=label) for label, color in colors.items()]
    place = {"loc": "upper center", "bbox_to_anchor": (0.5, 0)}
    ax.legend(handles=handles, ncols=5, frameon=False, fontsize=9, **place)
    add_source(fig, f"{SOURCE} Country outlines: Natural Earth.")
    return fig


def main() -> None:
    """Save the figures of the README."""
    world = clean(load_raw(), load_sources(), countries=None)
    levels = level_table(world, list(MAIN_COUNTRIES))
    figures = {
        "levels.png": plot_levels({"Recorded beer consumption per adult": levels}),
        "change_map.png": plot_change_map(change_map(world), load_shapes()),
    }
    DOCS.mkdir(exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(DOCS / name, dpi=150)
        print(f"Saved {DOCS / name}")


if __name__ == "__main__":
    main()
