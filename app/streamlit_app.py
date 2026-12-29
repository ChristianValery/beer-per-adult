"""Interactive view of recorded beer consumption per adult.

Run from the repository root: streamlit run app/streamlit_app.py
"""

import pandas as pd
import streamlit as st

from beer_per_adult import app_support, world_map
from beer_per_adult.clean import MAIN_COUNTRIES, REFERENCE_YEAR
from beer_per_adult.shapes import load_shapes
from beer_per_adult.style import SOURCE, UNIT

REPOSITORY = "https://github.com/ChristianValery/beer-per-adult"
DATA_PAGE = "https://ourworldindata.org/grapher/beer-consumption-per-person"
ONE_DAY = 24 * 60 * 60
LEVEL_VIEW, CHANGE_VIEW = "Level in one year", "Change since 2000"

ABOUT = f"""
This application shows recorded beer consumption per adult in 187 countries since 1961. The
study behind it looks closely at Cameroon, Germany and Belgium, then at the world since 2000.

### What the data show

**Cameroon, Germany and Belgium**

1. **Since 2000, Germany and Belgium get closer to Cameroon** because their consumption
   declines, not because Cameroon catches up. This may have stopped after 2013.
2. **Consumption has declined for about fifty years in Germany and Belgium.** In Cameroon, it
   rose until 1985, then fell until the end of the 1990s. No change of trend is established since.
3. **The change of source of 2000 explains more than a third** of the fall in the ratio of
   Germany to Cameroon since 1961.

**The world since 2000**, for the 165 countries that can be compared

4. **More countries rise than fall:** 109 against 56. But a trend is statistically established
   in only nine: it rises in Cambodia, Chile, Laos and Vietnam, and falls in Australia, Belgium,
   Canada, Germany and Kiribati.
5. **No worldwide convergence is established.** A moderate one remains possible.

The WHO has since revised its values. With them, the list of established trends changes: the
decline of Belgium since 2000, for example, is no longer established.

### How to read the application

- **Explore** compares up to eight countries. From 2000 on, lines break where the source changes: a
  step at that date may come from the method, not from behaviour.
- **Map** shows the level in one year, or the change between the means of 2000-2004 and
  2018-2022. The change is not computed for countries whose source changes after 2000.
- **Recorded as zero** is not the same as **no data**. A zero may also hide missing data: it is
  shown apart, never corrected.

### What is measured

*Recorded* consumption of beer per adult aged 15 and over, estimated from production, trade,
sales and taxes. Most home-made drinks escape it, except where the source is the FAO (such as
Cameroon, Gabon and Nigeria before 2000), whose figures may include some of them.

*Litres of beer, 5% equivalent* are litres of pure alcohol divided by 0.05. They are a
standardised unit, not the volume actually drunk: real beers are weaker or stronger.

No value is corrected or interpolated, and no cause is tested.

### Sources

- **Data:** World Health Organization, Global Health Observatory (2026), with minor processing
  by [Our World in Data]({DATA_PAGE}). The WHO does not endorse this application.
- **Country outlines:** [Natural Earth](https://www.naturalearthdata.com/), simplified. They
  express no position on disputed borders.
- **Methods, tests and notebooks:** [source code]({REPOSITORY}).
"""


# The chart toolbar would offer the data as a CSV file, which their terms of use may not allow.
HIDE_TOOLBAR = "<style>[data-testid='stElementToolbar'] {display: none}</style>"


@st.cache_data(ttl=ONE_DAY, show_spinner="Downloading the data…")
def get_data() -> app_support.AppData:
    return app_support.load_app_data()


@st.cache_data(ttl=ONE_DAY, show_spinner=False)
def get_change() -> pd.DataFrame:
    return world_map.change_map(get_data().table)


@st.fragment
def show_explorer(data: app_support.AppData) -> None:
    """Show the controls, the chart, its warnings and the key figures."""
    years = data.table["year"]
    left, right = st.columns(2)
    countries = left.multiselect(
        f"Countries ({app_support.MAX_COUNTRIES} at most)",
        app_support.country_options(data.table),
        default=list(MAIN_COUNTRIES),
        max_selections=app_support.MAX_COUNTRIES,
    )
    unit = right.radio("Unit", list(app_support.UNITS))
    start, end = world_map.FIRST_YEAR, int(years.max())
    first, last = st.slider("Years", start, end, (start, end))

    selection = app_support.select(data.table, countries, first, last)
    if selection.empty:
        st.info("No data for this selection. Choose at least one country, or other years.")
        return

    st.markdown(f"**{unit}**")
    st.altair_chart(app_support.build_chart(selection, unit))
    st.caption(f"{SOURCE} Data updated on {data.source_updated}.")

    notes = app_support.reading_notes(selection, first, last, unit)
    if notes:
        st.warning("\n".join(f"- {note}" for note in notes))

    st.subheader("Key figures, by source")
    st.caption(f"{unit}. Values from different sources are not directly comparable.")
    st.table(app_support.source_summary(selection, app_support.UNITS[unit]).set_index("Country"))


@st.fragment
def show_map(data: app_support.AppData) -> None:
    """Show the world in one year, or the change since 2000."""
    view = st.radio("View", [LEVEL_VIEW, CHANGE_VIEW], horizontal=True)
    if view == LEVEL_VIEW:
        last = int(data.table["year"].max())
        year = st.slider("Year", world_map.FIRST_YEAR, last, last)
        rows, colors = world_map.level_map(data.table, year), world_map.LEVEL_COLORS
        st.markdown(f"**{UNIT}, {year}**")
    else:
        year = None
        rows, colors = get_change(), world_map.CHANGE_COLORS
        st.markdown(f"**{UNIT}: mean of 2018-2022 minus mean of 2000-2004**")
    classes = app_support.map_classes(rows, colors)
    st.html(app_support.legend_html(classes))
    st.vega_lite_chart(app_support.build_map(load_shapes(), rows, classes), width="stretch")
    st.caption(
        f"{SOURCE} Data updated on {data.source_updated}. Country outlines: Natural Earth; "
        "they express no position on disputed borders. Small countries are hard to see here: "
        "find them in the Explore tab."
    )
    if year is not None and year < REFERENCE_YEAR:
        st.warning(
            f"{len(rows)} countries have a value in {year}. Most countries change source between "
            "1999 and 2000: do not read a difference with a later map as a change in behaviour."
        )
    if view == CHANGE_VIEW:
        st.info(
            "The change is in litres: from a very low level, a percentage would be huge. It is "
            "not computed for countries whose source changes after 2000."
        )


def main() -> None:
    st.set_page_config(page_title="Beer per adult", page_icon="🍺", layout="wide")
    st.html(HIDE_TOOLBAR)
    st.title("Recorded beer consumption per adult")
    try:
        data = get_data()
    except app_support.DataUnavailableError:
        st.error(
            "The data source cannot be reached or has changed its format. "
            f"Please try again later, or see the [original page]({DATA_PAGE})."
        )
        st.stop()
    if not data.matches_notebooks:
        st.info(
            "The source has been updated since the analysis: figures here may differ slightly "
            "from those of the notebooks and of the About tab."
        )
    explore, world, about = st.tabs(["Explore", "Map", "About"])
    with explore:
        show_explorer(data)
    with world:
        show_map(data)
    with about:
        st.markdown(ABOUT)


main()
