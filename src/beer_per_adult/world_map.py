"""What each country shows on the world map: a class, which sets its colour, and details.

Values are grouped into classes, so that a few extreme countries do not hide the others.
Zeros, absent data and changes of source are separate classes, never read as low values.
"""

import pandas as pd

from beer_per_adult.clean import FLAG_NEAR_ZERO, REFERENCE_YEAR

# In 1960, only two countries have a value.
FIRST_YEAR = 1961
# Means of five years, so that no single year decides the result. See notebook 3.
EARLY, LATE = (2000, 2004), (2018, 2022)
MIN_YEARS = 4

UNKNOWN_SOURCE = "Not documented"

ZERO = "Recorded as zero"
NO_DATA = "No data"
NEW_SOURCE = "Source changed after 2000"
SPECIAL_COLORS = {ZERO: "#858585", NEW_SOURCE: "#b0b0b0", NO_DATA: "#dedede"}

LEVEL_LIMITS = [0, 0.5, 1, 2, 3, 5, 7, float("inf")]
LEVEL_COLORS = {
    "Up to 0.5": "#d6e6fa",
    "0.5 to 1": "#b1cef5",
    "1 to 2": "#86b3ee",
    "2 to 3": "#5b97e4",
    "3 to 5": "#2f78cf",
    "5 to 7": "#1b569f",
    "More than 7": "#0c3468",
}
CHANGE_LIMITS = [-float("inf"), -2, -1, -0.25, 0.25, 1, 2, float("inf")]
CHANGE_COLORS = {
    "Down by more than 2": "#a33c08",
    "Down by 1 to 2": "#e57a3c",
    "Down by 0.25 to 1": "#f7c4a3",
    "Within 0.25": "#f7f2e2",
    "Up by 0.25 to 1": "#b1cef5",
    "Up by 1 to 2": "#5b97e4",
    "Up by more than 2": "#1b569f",
}

LEVEL_DETAILS = ["Litres", "Source", "Note"]
CHANGE_DETAILS = ["Mean 2000-2004", "Mean 2018-2022", "Change", "Note"]


def year_ranges(years: pd.Series) -> str:
    """Write years compactly: 1990, 1991, 1992 and 1995 become "1990-1992, 1995"."""
    ordered = years.sort_values()
    groups = ordered.groupby((ordered.diff() != 1).cumsum())
    return ", ".join(
        str(part.min()) if len(part) == 1 else f"{part.min()}-{part.max()}" for _, part in groups
    )


def level_note(row: pd.Series) -> str:
    """Return the reservations about one yearly value."""
    notes = {
        "A zero may mean that data are absent.": row["litres_pure_alcohol"] == 0,
        "Suspect value, close to zero.": row["quality_flag"] == FLAG_NEAR_ZERO,
        "First year of a new source.": row["is_source_change"],
        "Unusual change from the previous year.": row["is_jump"],
    }
    return " ".join(note for note, applies in notes.items() if applies) or "-"


def level_map(data: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return the class and the details of every country with a value in ``year``."""
    rows = data[(data["year"] == year) & data["litres_pure_alcohol"].notna()]
    litres = rows["litres_pure_alcohol"]
    classes = pd.cut(litres, LEVEL_LIMITS, labels=list(LEVEL_COLORS)).astype(object)
    return pd.DataFrame(
        {
            "iso3": rows["iso3"],
            "Country": rows["country"],
            "Class": classes.mask(litres == 0, ZERO),
            "Litres": litres.map("{:.2f}".format),
            "Source": rows["source"].fillna(UNKNOWN_SOURCE).str.replace("*", "", regex=False),
            "Note": [level_note(row) for _, row in rows.iterrows()],
        }
    ).reset_index(drop=True)


def period_mean(rows: pd.DataFrame, period: tuple[int, int]) -> float | None:
    """Return the mean of a period, or None if too many of its years are missing."""
    values = rows.loc[rows["year"].between(*period), "litres_pure_alcohol"].dropna()
    return float(values.mean()) if len(values) >= MIN_YEARS else None


def new_source_years(rows: pd.DataFrame) -> pd.Series:
    """Return the years after 2000 in which one country has a new source.

    An undocumented year next to a documented one also counts: the source may differ.
    """
    ordered = rows.sort_values("year")
    source = ordered["source"].fillna(UNKNOWN_SOURCE)
    changed = (source != source.shift()) & (ordered["year"] > REFERENCE_YEAR)
    return ordered.loc[changed, "year"]


def change_row(rows: pd.DataFrame) -> dict[str, str]:
    """Return the class and the details of the change of one country since 2000."""
    early, late = period_mean(rows, EARLY), period_mean(rows, LATE)
    later = rows[rows["year"] > REFERENCE_YEAR]
    row = {
        CHANGE_DETAILS[0]: "-" if early is None else f"{early:.2f}",
        CHANGE_DETAILS[1]: "-" if late is None else f"{late:.2f}",
        "Change": "-",
        "Note": "-",
    }
    if early is None or late is None:
        return row | {"Class": NO_DATA}
    if rows["litres_pure_alcohol"].max() == 0:
        return row | {"Class": ZERO, "Note": "Zeros may mean that data are absent."}
    new_source = new_source_years(rows)
    if len(new_source):
        years = year_ranges(new_source)
        return row | {"Class": NEW_SOURCE, "Note": f"New source in {years}: no change computed."}
    change = late - early
    relative = f" ({late / early - 1:+.0%})" if early > 0 else ""
    if later["is_jump"].any():
        years = year_ranges(later.loc[later["is_jump"], "year"])
        row["Note"] = f"Unusual change from one year to the next: {years}."
    label = pd.cut([change], CHANGE_LIMITS, labels=list(CHANGE_COLORS))[0]
    return row | {"Class": label, "Change": f"{change:+.2f}{relative}"}


def change_map(data: pd.DataFrame) -> pd.DataFrame:
    """Return the change of every country since 2000, never computed across sources."""
    recent = data[data["year"] >= REFERENCE_YEAR]
    return pd.DataFrame(
        [
            {"iso3": iso3, "Country": country, **change_row(rows)}
            for (iso3, country), rows in recent.groupby(["iso3", "country"])
        ]
    )


def add_values(shapes: dict, rows: pd.DataFrame) -> list[dict]:
    """Attach the class and the details to each outline; the others are shown without data."""
    details = rows.columns.drop("iso3")
    known = rows.set_index("iso3").to_dict("index")
    features = []
    for shape in shapes["features"]:
        properties = shape["properties"]
        empty = dict.fromkeys(details, "-") | {"Country": properties["name"], "Class": NO_DATA}
        values = known.get(properties["iso3"], empty)
        features.append({"type": "Feature", "geometry": shape["geometry"], **values})
    return features
