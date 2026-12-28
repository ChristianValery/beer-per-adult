"""Compare the raw data with the control values set in the project scope.

Also check that every country of the data can be drawn on the map.

Usage: python -m beer_per_adult.checks
"""

import pandas as pd

from beer_per_adult.clean import load_raw
from beer_per_adult.shapes import load_shapes

# Dataset version updated on 2026-05-22.
CONTROLS = pd.DataFrame(
    [
        ("Cameroon", 1961, 2022, 62, 2.440065),
        ("Germany", 1961, 2022, 62, 4.85),
        ("Belgium", 1963, 2022, 60, 3.8868997),
    ],
    columns=["country", "first_year", "last_year", "rows", "value_2022"],
).set_index("country")

# Only absorbs floating-point noise.
TOLERANCE = 1e-6


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    """Return, per control country, the quantities listed in ``CONTROLS``."""
    by_country = raw.groupby("country")["year"]
    summary = by_country.agg(first_year="min", last_year="max", rows="size")
    in_2022 = raw[raw["year"] == 2022].set_index("country")["litres_pure_alcohol"]
    return summary.assign(value_2022=in_2022).reindex(CONTROLS.index)


def compare(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per country and control, with expected, actual and match."""
    table = pd.DataFrame(
        {
            "expected": CONTROLS.stack(),
            "actual": summarise(raw).stack().reindex(CONTROLS.stack().index),
        }
    )
    table["match"] = (table["expected"] - table["actual"]).abs() <= TOLERANCE
    return table.rename_axis(["country", "control"]).reset_index()


def countries_without_shape(raw: pd.DataFrame, shapes: dict) -> list[str]:
    """Return the countries of the data whose code has no outline on the map."""
    codes = {shape["properties"]["iso3"] for shape in shapes["features"]}
    coded = raw.dropna(subset=["iso3"])
    return sorted(coded.loc[~coded["iso3"].isin(codes), "country"].unique())


def main() -> None:
    raw = load_raw()
    table = compare(raw)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.7f}"))
    if not table["match"].all():
        raise SystemExit("Control values differ: stop and investigate.")
    print("All control values match.")
    missing = countries_without_shape(raw, load_shapes())
    if missing:
        raise SystemExit(f"Countries absent from the map: {', '.join(missing)}")
    print(f"All {raw['iso3'].nunique()} countries have an outline on the map.")


if __name__ == "__main__":
    main()
