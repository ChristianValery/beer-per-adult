"""Interactive view of recorded beer consumption per adult.

Run from the repository root: streamlit run app/streamlit_app.py
"""

import streamlit as st

from beer_per_adult import app_support
from beer_per_adult.clean import MAIN_COUNTRIES
from beer_per_adult.style import SOURCE

REPOSITORY = "https://github.com/ChristianValery/beer-per-adult"
DATA_PAGE = "https://ourworldindata.org/grapher/beer-consumption-per-person"
ONE_DAY = 24 * 60 * 60

ABOUT = f"""
### What the data show

1. **Since 2000, Germany and Belgium get closer to Cameroon** because their consumption
   declines, not because Cameroon catches up. This may have stopped after 2013.
2. **Consumption has declined for about fifty years in Germany and Belgium.** In Cameroon, it
   rose until 1985, then fell until the end of the 1990s. No change of trend is established since.
3. **The change of source of 2000 explains more than a third** of the fall in the ratio of
   Germany to Cameroon since 1961.

### What is measured

*Recorded* consumption of beer per adult aged 15 and over, estimated from production, trade,
sales and taxes. Most home-made drinks escape it, except where the source is the FAO (Cameroon,
Gabon and Nigeria before 2000), whose figures may include some of them.

*Litres of beer, 5% equivalent* are litres of pure alcohol divided by 0.05. They are a
standardised unit, not the volume actually drunk: real beers are weaker or stronger.

No value is corrected or interpolated.

### Source

World Health Organization, Global Health Observatory (2026), with minor processing by
[Our World in Data]({DATA_PAGE}). The WHO does not endorse this application.

Methods, tests and notebooks: [source code]({REPOSITORY}).
"""


# The chart toolbar would offer the data as a CSV file, which their terms of use may not allow.
HIDE_TOOLBAR = "<style>[data-testid='stElementToolbar'] {display: none}</style>"


@st.cache_data(ttl=ONE_DAY, show_spinner="Downloading the data…")
def get_data() -> app_support.AppData:
    return app_support.load_app_data()


def show_explorer(data: app_support.AppData) -> None:
    """Show the controls, the chart, its warnings and the key figures."""
    years = data.table["year"]
    left, right = st.columns(2)
    countries = left.multiselect(
        "Countries", app_support.APP_COUNTRIES, default=list(MAIN_COUNTRIES)
    )
    unit = right.radio("Unit", list(app_support.UNITS))
    first, last = st.slider(
        "Years", int(years.min()), int(years.max()), (int(years.min()), int(years.max()))
    )

    selection = app_support.select(data.table, countries, first, last)
    if selection.empty:
        st.info("No data for this selection. Choose at least one country, or other years.")
        return

    st.markdown(f"**{unit}**")
    st.altair_chart(app_support.build_chart(selection, unit))
    st.caption(f"{SOURCE} Data updated on {data.source_updated}.")

    notes = app_support.reading_notes(countries, first, last, unit)
    if notes:
        st.warning("\n".join(f"- {note}" for note in notes))

    st.subheader("Key figures, by source")
    st.caption(f"{unit}. Values from different sources are not directly comparable.")
    st.table(app_support.source_summary(selection, app_support.UNITS[unit]).set_index("Country"))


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
    explore, about = st.tabs(["Explore", "About"])
    with explore:
        show_explorer(data)
    with about:
        st.markdown(ABOUT)


main()
