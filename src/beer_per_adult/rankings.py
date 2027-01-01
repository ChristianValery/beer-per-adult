"""Rankings of countries, and of regions through the countries they contain.

A region is described by its median country. This is not the consumption of its average
adult, which would require the population of each country.
"""

import pandas as pd

from beer_per_adult.clean import REFERENCE_YEAR
from beer_per_adult.world_map import EARLY, LATE, new_source_years, period_mean, year_ranges

LEVEL, CHANGE = "Level, mean of 2018-2022", "Change since 2000-2004"
CONTINENT, SUBREGION = "Continent", "Subregion"
WORLD = "World"
# The median of one or two countries does not describe a region.
MIN_COUNTRIES = 3

RANKED = "Ranked"
ZERO = "Recorded as zero"
NEW_SOURCE = "Source changed after 2000"
MISSING = "Missing years"


def region_table(shapes: dict) -> pd.DataFrame:
    """Return the continent and the subregion of each country code."""
    rows = [
        {"iso3": p["iso3"], CONTINENT: p["continent"], SUBREGION: p["subregion"]}
        for p in (shape["properties"] for shape in shapes["features"])
        if p["iso3"]
    ]
    return pd.DataFrame(rows)


def country_value(rows: pd.DataFrame, measure: str) -> dict[str, object]:
    """Return the value of one country, or the reason why it cannot be ranked."""
    periods = [LATE] if measure == LEVEL else [EARLY, LATE]
    result = {"Litres": None, "Note": "-"}
    means = [period_mean(rows, period) for period in periods]
    if None in means:
        return result | {"Status": MISSING}
    used = pd.concat([rows[rows["year"].between(*period)] for period in periods])
    if (used["litres_pure_alcohol"] == 0).any():
        return result | {"Status": ZERO}
    if measure == LEVEL:
        return result | {"Status": RANKED, "Litres": means[0]}
    recent = rows[rows["year"] >= REFERENCE_YEAR]
    if len(new_source_years(recent)):
        return result | {"Status": NEW_SOURCE}
    jumps = recent.loc[recent["is_jump"] & (recent["year"] > REFERENCE_YEAR), "year"]
    if len(jumps):
        result["Note"] = f"Unusual change from one year to the next: {year_ranges(jumps)}"
    return result | {"Status": RANKED, "Litres": means[1] - means[0]}


def country_values(data: pd.DataFrame, regions: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Return one row per country, with its regions, its value and its status."""
    values = [
        {"iso3": iso3, "Country": country, **country_value(rows, measure)}
        for (iso3, country), rows in data.groupby(["iso3", "country"])
    ]
    table = pd.DataFrame(values).astype({"Litres": float})
    return table.merge(regions, how="left", on="iso3")


def in_zone(values: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Keep the countries of a continent or of a subregion."""
    if zone == WORLD:
        return values
    return values[(values[CONTINENT] == zone) | (values[SUBREGION] == zone)]


def add_rank(table: pd.DataFrame, column: str, descending: bool) -> pd.DataFrame:
    """Sort the rows and number them; equal values share the same rank."""
    ranks = table[column].rank(method="min", ascending=not descending).astype(int)
    ordered = table.assign(Rank=ranks).sort_values(["Rank", table.columns[0]])
    return ordered[["Rank", *table.columns]].reset_index(drop=True)


def rank_countries(values: pd.DataFrame, descending: bool = True) -> pd.DataFrame:
    """Rank the countries that can be compared."""
    ranked = values.loc[values["Status"] == RANKED, ["Country", SUBREGION, "Litres", "Note"]]
    return add_rank(ranked, "Litres", descending)


def rank_regions(values: pd.DataFrame, level: str, descending: bool = True) -> pd.DataFrame:
    """Rank continents or subregions by their median country."""
    rows = []
    for region, countries in values.groupby(level):
        ranked = countries[countries["Status"] == RANKED].set_index("Country")["Litres"]
        if len(ranked) < MIN_COUNTRIES:
            continue
        rows.append(
            {
                level: region,
                "Median": ranked.median(),
                "Lowest": ranked.min(),
                "Lowest country": ranked.idxmin(),
                "Highest": ranked.max(),
                "Highest country": ranked.idxmax(),
                "Countries ranked": len(ranked),
                "Not ranked": len(countries) - len(ranked),
            }
        )
    return add_rank(pd.DataFrame(rows), "Median", descending) if rows else pd.DataFrame()


def small_regions(values: pd.DataFrame, level: str) -> list[str]:
    """Return the regions with too few countries to be ranked."""
    counts = (values["Status"] == RANKED).groupby(values[level]).sum()
    return list(counts.index[counts < MIN_COUNTRIES])


def unranked(values: pd.DataFrame) -> dict[str, list[str]]:
    """Return the countries left out, by reason."""
    left_out = values[values["Status"] != RANKED]
    return {reason: sorted(rows["Country"]) for reason, rows in left_out.groupby("Status")}
