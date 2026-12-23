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
from beer_per_adult.style import BEER_UNIT, COUNTRY_COLORS, SECONDARY, UNIT

APP_COUNTRIES = MAIN_COUNTRIES + COMPARISON_COUNTRIES
# The Czech series is only consistent from this year; its source is documented from 1993.
CZECH_START = 1991
NO_SOURCE = "Not documented"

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
        table = clean(raw, sources, APP_COUNTRIES)
        table["source"] = table["source"].fillna(NO_SOURCE)
        updated = source_updates({METADATA_NAME: contents[METADATA_NAME]})[-1]
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as error:
        raise DataUnavailableError(str(error)) from error
    documented = (table["country"] != "Czechia") | (table["year"] >= CZECH_START)
    return AppData(
        table=table[documented & table["litres_pure_alcohol"].notna()].reset_index(drop=True),
        source_updated=updated,
        matches_notebooks=bool(compare(raw)["match"].all()),
    )


def select(table: pd.DataFrame, countries: list[str], first: int, last: int) -> pd.DataFrame:
    """Return the rows of the chosen countries and years."""
    return table[table["country"].isin(countries) & table["year"].between(first, last)]


def reading_notes(countries: list[str], first: int, last: int, unit: str) -> list[str]:
    """Return the warnings that apply to the current selection."""
    notes = []
    if first < REFERENCE_YEAR <= last:
        notes.append(
            "**All countries change source between 1999 and 2000.** Lines are interrupted there: "
            "a step at that date may come from the method, not from behaviour."
        )
    if "Germany" in countries and first <= 1990:
        notes.append(
            "**Germany:** until 1990 the values very probably cover West Germany only. The source "
            "changes in 1991, and the calculation method in 1993."
        )
    if "Belgium" in countries and first < 1963:
        notes.append("**Belgium:** the series starts in 1963.")
    if "Czechia" in countries and first < 1993:
        notes.append(
            f"**Czechia:** shown from {CZECH_START}, because what earlier values cover is unknown. "
            "The source is not documented before 1993."
        )
    if "Czechia" in countries and unit == BEER_UNIT:
        notes.append(
            "**Czechia:** the WHO appears to convert Czech beer at 4% alcohol. This 5% equivalent "
            "understates the volume actually drunk by about a fifth."
        )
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
                "Change": f"{last[column] / first[column] - 1:+.0%}",
                "Highest (year)": f"{highest[column]:.2f} ({highest['year']})",
                "Source": source.replace("**", ""),
            }
        )
    return pd.DataFrame(rows)


def build_chart(selection: pd.DataFrame, unit: str) -> alt.LayerChart:
    """Draw the selection, with lines interrupted at the change of source of 2000."""
    column = UNITS[unit]
    data = selection[["country", "year", "source", column]].rename(columns={column: "value"})
    data["source"] = data["source"].str.replace("**", "", regex=False)
    data["period"] = data["year"].ge(REFERENCE_YEAR).map({False: "before", True: "since"})
    countries = [country for country in COUNTRY_COLORS if country in set(data["country"])]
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
        scale=alt.Scale(domain=countries, range=[COUNTRY_COLORS[name] for name in countries]),
        legend=alt.Legend(orient="top", symbolOpacity=1),
    )
    base = alt.Chart(data).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeWidth=2).encode(detail="period:N")
    points = base.mark_circle(size=45, opacity=0.55).encode(
        tooltip=[
            alt.Tooltip("country:N", title="Country"),
            alt.Tooltip("year:Q", title="Year", format="d"),
            alt.Tooltip("value:Q", title="Litres per adult", format=".2f"),
            alt.Tooltip("source:N", title="Source"),
        ]
    )
    layers = [lines, points]
    if first < REFERENCE_YEAR <= last:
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
