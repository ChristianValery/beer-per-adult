"""Data, notices and chart of the application, independent of its layout."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import pandas as pd

from beer_per_adult.checks import compare
from beer_per_adult.clean import (
    COMPARISON_COUNTRIES,
    FLAG_NEAR_ZERO,
    MAIN_COUNTRIES,
    REFERENCE_YEAR,
    clean,
    load_raw,
    load_sources,
)
from beer_per_adult.download import (
    CSV_NAME,
    DATASETS,
    METADATA_NAME,
    WHO_SOURCES_NAME,
    fetch,
    source_updates,
)
from beer_per_adult.rankings import CHANGE
from beer_per_adult.style import BEER_UNIT, COUNTRY_COLORS, EXTRA_COLOR, SECONDARY, UNIT
from beer_per_adult.world_map import (
    NO_DATA,
    SPECIAL_COLORS,
    UNKNOWN_SOURCE,
    add_values,
    year_ranges,
)

# The countries of the notebooks: listed first, each with its own colour.
STUDIED_COUNTRIES = MAIN_COUNTRIES + COMPARISON_COUNTRIES
# One colour each, and a chart that remains readable.
MAX_COUNTRIES = 8
# The Czech series is only consistent from this year; its source is documented from 1993.
CZECH_START = 1991

# Rows shown in the chart of a ranking; the table has them all.
TOP_COUNTRIES = 15
BAR_HEIGHT = 26

# Label shown to the reader -> column.
UNITS = {UNIT: "litres_pure_alcohol", BEER_UNIT: "litres_beer_equiv"}


class DataUnavailableError(Exception):
    """The source could not be reached, or its format has changed."""


@dataclass(frozen=True)
class AppData:
    """Cleaned data, with the date of the source and its agreement with the notebooks."""

    table: pd.DataFrame
    source_updated: str
    matches_notebooks: bool


def load_app_data(fetcher: Callable[[str], bytes] = fetch) -> AppData:
    """Download and clean the data; nothing replaces them if the source fails."""
    urls = DATASETS["owid"] | {WHO_SOURCES_NAME: DATASETS["who"][WHO_SOURCES_NAME]}
    try:
        contents = {name: fetcher(url) for name, url in urls.items()}
        with TemporaryDirectory() as folder:
            for name, content in contents.items():
                (Path(folder) / name).write_bytes(content)
            raw = load_raw(Path(folder) / CSV_NAME)
            sources = load_sources(Path(folder) / WHO_SOURCES_NAME)
        table = clean(raw, sources, countries=None)
        table["source"] = table["source"].fillna(UNKNOWN_SOURCE)
        updated = source_updates({METADATA_NAME: contents[METADATA_NAME]})[-1]
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as error:
        raise DataUnavailableError(str(error)) from error
    documented = (table["country"] != "Czechia") | (table["year"] >= CZECH_START)
    return AppData(
        table=table[documented & table["litres_pure_alcohol"].notna()].reset_index(drop=True),
        source_updated=updated,
        matches_notebooks=bool(compare(raw)["match"].all()),
    )


def country_options(table: pd.DataFrame) -> list[str]:
    """Return every country, those of the notebooks first."""
    return [*STUDIED_COUNTRIES, *sorted(set(table["country"]) - set(STUDIED_COUNTRIES))]


def chart_colors(countries: list[str]) -> dict[str, str]:
    """Give each country its colour: the studied ones keep theirs, others take a free one."""
    own = {name: COUNTRY_COLORS[name] for name in STUDIED_COUNTRIES}
    # Colours of the main countries are given last, to limit confusion with them.
    free = [EXTRA_COLOR, *reversed([own[n] for n in own if n not in countries])]
    return {name: own[name] if name in own else free.pop(0) for name in countries}


def line_parts(rows: pd.DataFrame) -> pd.Series:
    """Number the parts of the line of each country, interrupted at the changes of source.

    Before 2000, documented changes do not interrupt lines: they are given as warnings.
    In 2000, a line continues only where the source is documented and stays the same.
    """
    changed = rows["source"] != rows.groupby("country")["source"].shift()
    unknown = (rows["source"] == UNKNOWN_SOURCE) & (rows["year"] == REFERENCE_YEAR)
    breaks = (changed | unknown) & (rows["year"] >= REFERENCE_YEAR)
    return breaks.astype(int).groupby(rows["country"]).cumsum()


def select(table: pd.DataFrame, countries: list[str], first: int, last: int) -> pd.DataFrame:
    """Return the rows of the chosen countries and years."""
    return table[table["country"].isin(countries) & table["year"].between(first, last)]


def country_notes(rows: pd.DataFrame, first: int, unit: str) -> list[str]:
    """Return the reservations about one country, within the years shown."""
    country, years = rows["country"].iloc[0], rows["year"]
    litres = rows["litres_pure_alcohol"]
    changes, jumps = rows["is_source_change"], rows["is_jump"]
    unknown = rows["source"] == UNKNOWN_SOURCE
    notes = []
    if country == "Germany" and first <= 1990:
        notes.append(
            "until 1990 the values very probably cover West Germany only. The source "
            "changes in 1991, and the calculation method in 1993"
        )
    if country == "Czechia" and first < CZECH_START:
        notes.append(f"shown from {CZECH_START}, because what earlier values cover is unknown")
    elif years.min() > first:
        notes.append(f"the series starts in {years.min()}")
    if country == "Czechia" and unit == BEER_UNIT:
        notes.append(
            "the WHO appears to convert Czech beer at 4% alcohol. This 5% equivalent "
            "understates the volume actually drunk by about a fifth"
        )
    if unknown.any():
        notes.append(f"the source is not documented ({year_ranges(years[unknown])})")
    if (litres == 0).any():
        notes.append(
            f"recorded as zero ({year_ranges(years[litres == 0])}), "
            "which may mean that data are absent"
        )
    near_zero = rows["quality_flag"] == FLAG_NEAR_ZERO
    if near_zero.any():
        notes.append(f"suspect values, close to zero ({year_ranges(years[near_zero])})")
    later = changes & (years > REFERENCE_YEAR)
    if later.any():
        notes.append(f"the source changes again after 2000 ({year_ranges(years[later])})")
    if (jumps & ~changes).any():
        notes.append(
            "unusual change from one year to the next, without a documented change of source "
            f"({year_ranges(years[jumps & ~changes])})"
        )
    return notes


def reading_notes(selection: pd.DataFrame, first: int, last: int, unit: str) -> list[str]:
    """Return the warnings that apply to the current selection."""
    notes = []
    countries = list(selection["country"].unique())
    at_break = selection["is_source_change"] & (selection["year"] == REFERENCE_YEAR)
    changing = list(selection.loc[at_break, "country"])
    if first < REFERENCE_YEAR <= last and changing:
        everyone = len(changing) == len(countries) > 1
        subject = "All these countries" if everyone else ", ".join(changing)
        notes.append(
            f"**Change of source between 1999 and 2000: {subject}.** Lines are interrupted "
            "there: a step at that date may come from the method, not from behaviour."
        )
    for country, rows in selection.groupby("country", sort=False):
        reservations = country_notes(rows, first, unit)
        if reservations:
            notes.append(f"**{country}:** {'; '.join(reservations)}.")
    return notes


def source_summary(selection: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return one row per country and source: changes are never computed across sources."""
    rows = []
    for (country, source), part in selection.groupby(["country", "source"], sort=False):
        part = part.sort_values("year")
        first, last = part.iloc[0], part.iloc[-1]
        highest = part.loc[part[column].idxmax()]
        rows.append(
            {
                "Country": country,
                "Years": f"{first['year']}-{last['year']}",
                "First": f"{first[column]:.2f}",
                "Last": f"{last[column]:.2f}",
                "Change": f"{last[column] / first[column] - 1:+.0%}" if first[column] else "-",
                "Highest (year)": f"{highest[column]:.2f} ({highest['year']})",
                "Source": source.replace("**", ""),
            }
        )
    return pd.DataFrame(rows)


def build_chart(selection: pd.DataFrame, unit: str) -> alt.LayerChart:
    """Draw the selection, with lines interrupted at the changes of source since 2000."""
    column = UNITS[unit]
    data = selection[["country", "year", "source", column]].rename(columns={column: "value"})
    data["part"] = line_parts(data)
    data["source"] = data["source"].str.replace("**", "", regex=False)
    colors = chart_colors(list(data["country"].unique()))
    first, last = int(data["year"].min()), int(data["year"].max())

    x = alt.X(
        "year:Q",
        title=None,
        scale=alt.Scale(domain=[first - 0.5, last + 0.5], nice=False, zero=False),
        axis=alt.Axis(format="d", tickMinStep=1, grid=False),
    )
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=True))
    color = alt.Color(
        "country:N",
        title=None,
        scale=alt.Scale(domain=list(colors), range=list(colors.values())),
        legend=alt.Legend(orient="top", symbolOpacity=1, columns=4),
    )
    base = alt.Chart(data).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeWidth=2).encode(detail="part:N")
    points = base.mark_circle(size=45, opacity=0.55).encode(
        tooltip=[
            alt.Tooltip("country:N", title="Country"),
            alt.Tooltip("year:Q", title="Year", format="d"),
            alt.Tooltip("value:Q", title="Litres per adult", format=".2f"),
            alt.Tooltip("source:N", title="Source"),
        ]
    )
    layers = [lines, points]
    at_break = selection["is_source_change"] & (selection["year"] == REFERENCE_YEAR)
    if first < REFERENCE_YEAR and at_break.any():
        mark = pd.DataFrame({"year": [REFERENCE_YEAR - 0.5], "label": ["Change of source"]})
        rule = alt.Chart(mark).mark_rule(strokeDash=[2, 3], color=SECONDARY).encode(x=x)
        text = (
            alt.Chart(mark)
            .mark_text(align="left", dx=5, color=SECONDARY)
            .encode(x=x, y=alt.value(8), text="label:N")
        )
        layers = [rule, text, *layers]
    return (
        alt.layer(*layers)
        .properties(height=420, usermeta={"embedOptions": {"actions": False}})
        .configure_view(strokeWidth=0)
    )


def map_classes(rows: pd.DataFrame, colors: dict[str, str]) -> dict[str, str]:
    """Return the colour of each class of the map, with the special classes in use."""
    present = {*rows["Class"], NO_DATA}
    return colors | {name: color for name, color in SPECIAL_COLORS.items() if name in present}


def legend_html(classes: dict[str, str]) -> str:
    """Return a legend that wraps on narrow screens, unlike that of the map library."""
    items = "".join(
        "<span style='white-space:nowrap'><span style='display:inline-block;width:0.8em;"
        f"height:0.8em;margin-right:0.4em;background:{color}'></span>{name}</span>"
        for name, color in classes.items()
    )
    style = "display:flex;flex-wrap:wrap;gap:0.3em 1.2em;font-size:0.85rem"
    return f"<div style='{style}'>{items}</div>"


def build_map(shapes: dict, rows: pd.DataFrame, classes: dict[str, str]) -> dict:
    """Return the map of the world, one colour per class, in a projection that respects areas.

    The result is a Vega-Lite specification. The outlines are added after the conversion by
    Altair, which would check each of their points and take several seconds.
    """
    details = [name for name in rows.columns if name not in ("iso3", "Class")]
    chart = (
        alt.Chart(alt.NamedData("world"))
        .mark_geoshape(stroke="white", strokeWidth=0.4)
        .encode(
            color=alt.Color(
                "Class:N",
                title=None,
                scale=alt.Scale(domain=list(classes), range=list(classes.values())),
                legend=None,
            ),
            tooltip=[alt.Tooltip(f"{name}:N") for name in details],
        )
        .project("equalEarth")
        .properties(height=440, usermeta={"embedOptions": {"actions": False}})
        .configure_view(strokeWidth=0)
    )
    return chart.to_dict() | {"data": {"values": add_values(shapes, rows)}}


def ranking_axis(column: str, measure: str) -> alt.X:
    """Return the horizontal axis of a ranking, which always includes zero."""
    label = "+.1f" if measure == CHANGE else ".1f"
    return alt.X(f"{column}:Q", title=None, scale=alt.Scale(zero=True), axis=alt.Axis(format=label))


def finish_ranking(layers: list[alt.Chart], rows: int, measure: str) -> alt.LayerChart:
    """Add the zero line of a change, and a height that suits the number of rows."""
    if measure == CHANGE:
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color=SECONDARY)
        layers = [*layers, zero.encode(x="zero:Q")]
    return (
        alt.layer(*layers)
        .properties(height=BAR_HEIGHT * rows + 40, usermeta={"embedOptions": {"actions": False}})
        .configure_view(strokeWidth=0)
    )


def build_country_ranking(ranking: pd.DataFrame, measure: str) -> alt.LayerChart:
    """Draw the first countries of a ranking; those of the notebooks keep their colour."""
    data = ranking.head(TOP_COUNTRIES)
    colors = {name: COUNTRY_COLORS.get(name, SECONDARY) for name in data["Country"]}
    sign = "+.2f" if measure == CHANGE else ".2f"
    bars = (
        alt.Chart(data)
        .mark_bar(size=16)
        .encode(
            x=ranking_axis("Litres", measure),
            y=alt.Y("Country:N", title=None, sort=list(data["Country"])),
            color=alt.Color(
                "Country:N",
                scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Rank:Q"),
                alt.Tooltip("Country:N"),
                alt.Tooltip("Subregion:N"),
                alt.Tooltip("Litres:Q", format=sign),
                alt.Tooltip("Note:N"),
            ],
        )
    )
    return finish_ranking([bars], len(data), measure)


def build_region_ranking(ranking: pd.DataFrame, level: str, measure: str) -> alt.LayerChart:
    """Draw the median country of each region, and the range of its countries."""
    sign = "+.2f" if measure == CHANGE else ".2f"
    details = ["Rank", level, "Lowest country", "Highest country", "Countries ranked", "Not ranked"]
    tooltip = [alt.Tooltip(name, type="nominal") for name in details]
    tooltip[2:2] = [
        alt.Tooltip(f"{name}:Q", format=sign) for name in ("Median", "Lowest", "Highest")
    ]
    base = alt.Chart(ranking).encode(
        y=alt.Y(f"{level}:N", title=None, sort=list(ranking[level])), tooltip=tooltip
    )
    ranges = base.mark_rule(strokeWidth=3, color="#c4c4c4").encode(
        x=ranking_axis("Lowest", measure), x2="Highest:Q"
    )
    medians = base.mark_circle(size=130, opacity=1, color=EXTRA_COLOR).encode(
        x=ranking_axis("Median", measure)
    )
    return finish_ranking([ranges, medians], len(ranking), measure)
