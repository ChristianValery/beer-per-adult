"""Country outlines for the map, from Natural Earth (public domain).

The simplified file ``world.geojson`` is part of the package: the application does not
depend on another website, and the borders shown cannot change without notice.

Usage, only to rebuild that file: python -m beer_per_adult.shapes
"""

import json
from pathlib import Path

from beer_per_adult.download import fetch

SHAPES_PATH = Path(__file__).with_name("world.geojson")
SHAPES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/"
    "geojson/ne_50m_admin_0_countries.geojson"
)

# Antarctica, and two Australian island groups that share the code of Australia.
OMITTED = {"ATA", "IOA", "ATC"}
# Natural Earth writes -99 for territories without an ISO code.
NO_CODE = "-99"
# Decimals of a degree: 0.1 is about 11 km, below one pixel on a world map.
DECIMALS = 1

Ring = list[list[float]]


def signed_area(ring: Ring) -> float:
    """Return the area of a closed ring, positive when it turns counter-clockwise."""
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False)) / 2


def simplify_ring(ring: Ring, clockwise: bool) -> Ring:
    """Round the points of a closed ring and drop repeated ones.

    More decimals are kept for islands that would otherwise disappear. The direction matters:
    the map library fills the outside of a ring that turns the wrong way.
    """
    for decimals in range(DECIMALS, 7):
        points = [[round(x, decimals), round(y, decimals)] for x, y, *_ in ring]
        points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
        area = signed_area(points)
        if len(points) >= 4 and area != 0:
            return points if (area < 0) == clockwise else points[::-1]
    raise ValueError("Ring without area")


def simplify_shape(feature: dict) -> dict:
    """Keep the name, the code, the regions and the simplified outline of one feature."""
    properties, geometry = feature["properties"], feature["geometry"]
    single = geometry["type"] == "Polygon"
    polygons = [geometry["coordinates"]] if single else geometry["coordinates"]
    code = properties["ISO_A3_EH"]
    return {
        "type": "Feature",
        "properties": {
            "iso3": None if code == NO_CODE else code,
            "name": properties["NAME_EN"],
            "continent": properties["REGION_UN"],
            "subregion": properties["SUBREGION"],
        },
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [
                [simplify_ring(ring, clockwise=i == 0) for i, ring in enumerate(polygon)]
                for polygon in polygons
            ],
        },
    }


def build_shapes(source: dict) -> dict:
    """Return the simplified outlines of every territory shown on the map."""
    kept = [f for f in source["features"] if f["properties"]["ADM0_A3"] not in OMITTED]
    return {"type": "FeatureCollection", "features": [simplify_shape(f) for f in kept]}


def load_shapes(path: Path = SHAPES_PATH) -> dict:
    """Read the outlines; a territory without an ISO code has ``iso3`` set to None."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    shapes = build_shapes(json.loads(fetch(SHAPES_URL)))
    text = json.dumps(shapes, ensure_ascii=False, separators=(",", ":"))
    SHAPES_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved {SHAPES_PATH} ({len(shapes['features'])} territories)")


if __name__ == "__main__":
    main()
