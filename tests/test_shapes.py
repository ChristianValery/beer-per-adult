"""Tests of the country outlines, without the network."""

import pytest

from beer_per_adult.clean import COUNTRIES
from beer_per_adult.shapes import build_shapes, load_shapes, signed_area, simplify_ring

# Clockwise, as the map library expects for an outline.
SQUARE = [[0.0, 0.0], [0.0, 1.04], [1.04, 1.04], [1.04, 0.0], [0.0, 0.0]]


def feature(code: str, internal: str, ring: list[list[float]]) -> dict:
    """Return one fictitious Natural Earth feature."""
    return {
        "properties": {
            "ISO_A3_EH": code,
            "ADM0_A3": internal,
            "NAME_EN": internal.title(),
            "REGION_UN": "Land",
            "SUBREGION": "North Land",
        },
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def test_ring_is_rounded_and_keeps_its_direction() -> None:
    for ring in (SQUARE, SQUARE[::-1]):
        simple = simplify_ring(ring, clockwise=True)
        assert max(max(point) for point in simple) == 1.0
        assert signed_area(simple) < 0
    assert signed_area(simplify_ring(SQUARE, clockwise=False)) > 0


def test_small_island_does_not_disappear() -> None:
    island = [[x / 100, y / 100] for x, y in SQUARE]
    assert signed_area(simplify_ring(island, clockwise=True)) < 0


def test_ring_without_area_is_rejected() -> None:
    with pytest.raises(ValueError, match="without area"):
        simplify_ring([[0, 0], [1, 1], [2, 2], [0, 0]], clockwise=True)


def test_missing_code_is_kept_as_missing() -> None:
    source = {"features": [feature("AAA", "AAA", SQUARE), feature("-99", "BBB", SQUARE)]}
    properties = [shape["properties"] for shape in build_shapes(source)["features"]]
    regions = {"continent": "Land", "subregion": "North Land"}
    assert properties == [
        {"iso3": "AAA", "name": "Aaa"} | regions,
        {"iso3": None, "name": "Bbb"} | regions,
    ]


def test_omitted_territories_are_left_out() -> None:
    assert build_shapes({"features": [feature("ATA", "ATA", SQUARE)]})["features"] == []


def test_packaged_file_is_usable() -> None:
    features = load_shapes()["features"]
    codes = [f["properties"]["iso3"] for f in features if f["properties"]["iso3"]]
    assert len(codes) == len(set(codes))
    # Two countries whose code is missing from the usual column of Natural Earth.
    assert {"CMR", "DEU", "BEL", "FRA", "NOR"} <= set(codes)
    assert len(codes) > len(COUNTRIES)
    for shape in features:
        for polygon in shape["geometry"]["coordinates"]:
            assert signed_area(polygon[0]) < 0
            assert all(signed_area(hole) > 0 for hole in polygon[1:])
