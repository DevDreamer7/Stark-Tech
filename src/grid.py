"""Generate the 0.5-degree Nepal grid and map each cell to its nearest district."""

from __future__ import annotations

import pathlib
import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

# Detailed national boundary (lon, lat): Natural Earth 50m via world-atlas
# countries-50m (Nepal id 524), stored in data/nepal_border.json (202 points).
# This is the exact shape of Nepal. Short lines between points cut corners,
# so the thick map border below uses all points. Fallback: short polygon.
def _load_detailed_polygon():
    path = DATA_DIR / "nepal_border.json"
    try:
        import json as _json
        data = _json.loads(path.read_text(encoding="utf-8"))
        ring = [(float(lon), float(lat)) for lon, lat in data["ring_lonlat"]]
        if len(ring) >= 50:
            return ring
    except Exception:
        pass
    return None


_SIMPLE_POLYGON = [
    (80.05, 28.83), (80.65, 29.55), (81.00, 30.40), (81.90, 30.20), (82.50, 30.15),
    (83.30, 29.75), (84.00, 29.40), (84.80, 29.05), (85.50, 28.60), (86.20, 28.32),
    (86.50, 28.15), (87.20, 28.00), (88.00, 27.95), (88.17, 27.90), (87.90, 27.35),
    (87.50, 26.80), (86.90, 26.55), (86.50, 26.45), (85.80, 26.60), (85.00, 26.65),
    (84.30, 26.85), (84.00, 27.00), (83.20, 27.25), (82.50, 27.50), (81.80, 27.80),
    (81.50, 27.90), (80.80, 28.30), (80.50, 28.60),
]

_DETAILED = _load_detailed_polygon()
# One exact polygon (202 points, Natural Earth) drives the grid build
# AND the map clip. One shape everywhere gives a clean filled Nepal
# with no stray squares past the border.
NEPAL_POLYGON = _DETAILED if _DETAILED else _SIMPLE_POLYGON
NEPAL_BORDER_DETAILED = NEPAL_POLYGON

# District centroids (name, lat, lon)
DISTRICTS = [
    ("Kathmandu", 27.72, 85.32), ("Lalitpur", 27.66, 85.32), ("Bhaktapur", 27.68, 85.43),
    ("Dhading", 27.87, 84.90), ("Nuwakot", 27.92, 85.16), ("Rasuwa", 28.12, 85.36),
    ("Sindhupalchok", 27.95, 85.68), ("Dolakha", 27.85, 86.07), ("Ramechhap", 27.55, 86.05),
    ("Sindhuli", 27.28, 85.97), ("Chitwan", 27.58, 84.50), ("Makwanpur", 27.43, 85.03),
    ("Gorkha", 28.00, 84.63), ("Kaski", 28.21, 83.99), ("Tanahun", 27.92, 84.25),
    ("Syangja", 28.00, 83.78), ("Parbat", 28.23, 83.70), ("Baglung", 28.27, 83.59),
    ("Myagdi", 28.35, 83.57), ("Mustang", 28.75, 83.85), ("Manang", 28.55, 84.02),
    ("Palpa", 27.87, 83.55), ("Gulmi", 28.07, 83.27), ("Arghakhanchi", 27.95, 83.15),
    ("Pyuthan", 28.10, 82.86), ("Rolpa", 28.28, 82.63), ("Dang", 28.00, 82.30),
    ("Banke", 28.05, 81.75), ("Bardiya", 28.30, 81.40), ("Surkhet", 28.60, 81.62),
    ("Dailekh", 28.85, 81.72), ("Jajarkot", 28.85, 82.20), ("Rukum", 28.65, 82.30),
    ("Salyan", 28.38, 82.17), ("Dolpa", 29.00, 82.90), ("Mugu", 29.50, 82.30),
    ("Humla", 29.95, 81.85), ("Jumla", 29.28, 82.18), ("Kalikot", 29.15, 81.90),
    ("Bajura", 29.50, 81.40), ("Bajhang", 29.55, 81.20), ("Darchula", 29.85, 80.55),
    ("Baitadi", 29.50, 80.55), ("Dadeldhura", 29.30, 80.58), ("Doti", 29.27, 80.90),
    ("Achham", 29.10, 81.30), ("Kailali", 28.70, 80.90), ("Kanchanpur", 28.85, 80.40),
    ("Ilam", 26.90, 87.93), ("Jhapa", 26.60, 87.90), ("Dhankuta", 26.98, 87.35),
    ("Bhojpur", 27.17, 87.05), ("Okhaldhunga", 27.30, 86.50), ("Khotang", 27.20, 86.80),
    ("Udayapur", 26.90, 86.50), ("Sunsari", 26.60, 87.15), ("Morang", 26.60, 87.45),
    ("Saptari", 26.60, 86.75), ("Siraha", 26.65, 86.20), ("Dhanusha", 26.80, 85.95),
    ("Mahottari", 26.85, 85.80), ("Sarlahi", 27.00, 85.55), ("Rautahat", 27.00, 85.30),
    ("Bara", 27.10, 84.95), ("Parsa", 27.15, 84.75), ("Nawalparasi", 27.50, 83.90),
    ("Kapilvastu", 27.55, 83.05), ("Rupandehi", 27.60, 83.45), ("Panchthar", 27.15, 87.75),
    ("Terhathum", 27.17, 87.55), ("Sankhuwasabha", 27.65, 87.30), ("Taplejung", 27.55, 87.85),
]


def point_in_polygon(lon: float, lat: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def cell_intersects_nepal(lat: float, lon: float, step: float = 0.5) -> bool:
    """Return True if the 0.5-deg cell centered at (lat, lon) overlaps Nepal."""
    half = step / 2.0
    sample_points = [
        (lon, lat),
        (lon - half, lat - half),
        (lon - half, lat + half),
        (lon + half, lat - half),
        (lon + half, lat + half),
        (lon, lat - half),
        (lon, lat + half),
        (lon - half, lat),
        (lon + half, lat),
    ]
    return any(point_in_polygon(px, py, NEPAL_POLYGON) for px, py in sample_points)


def nearest_district(lat: float, lon: float) -> str:
    """Return the nearest Nepal district name for a cell center."""
    best_name = DISTRICTS[0][0]
    best_dist = float("inf")
    for name, dlat, dlon in DISTRICTS:
        dist_sq = (dlat - lat) ** 2 + (dlon - lon) ** 2
        if dist_sq < best_dist:
            best_dist = dist_sq
            best_name = name
    return best_name


def build_grid(step: float = 0.5) -> pd.DataFrame:
    """Create the 0.5-degree Nepal grid DataFrame."""
    rows = []
    lat = 26.5
    while lat <= 30.5 + 1e-9:
        lon = 80.0
        while lon <= 88.0 + 1e-9:
            lat_r = round(lat, 2)
            lon_r = round(lon, 2)
            if cell_intersects_nepal(lat_r, lon_r, step=step):
                rows.append(
                    {
                        "cell_id": f"{lat_r:.1f}_{lon_r:.1f}",
                        "lat": lat_r,
                        "lon": lon_r,
                        "district": nearest_district(lat_r, lon_r),
                    }
                )
            lon += step
        lat += step
    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    grid_df = build_grid(step=0.5)
    out_path = DATA_DIR / "grid_nepal.csv"
    grid_df.to_csv(out_path, index=False)
    print(f"Saved {len(grid_df)} Nepal grid cells to {out_path}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Map display grid (dashboard only; the forecast file is not changed)
# ---------------------------------------------------------------------------

def _clip_polygon_to_cell(polygon, lat_min, lat_max, lon_min, lon_max):
    """Sutherland-Hodgman clip of a (lon, lat) polygon to one cell box."""
    def clip(points, inside, intersect):
        if not points:
            return points
        out = []
        prev = points[-1]
        prev_in = inside(prev)
        for cur in points:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(intersect(prev, cur))
            prev, prev_in = cur, cur_in
        return out

    def at_lon(value):
        def cut(a, b):
            t = (value - a[0]) / (b[0] - a[0]) if b[0] != a[0] else 0.0
            return (value, a[1] + t * (b[1] - a[1]))
        return cut

    def at_lat(value):
        def cut(a, b):
            t = (value - a[1]) / (b[1] - a[1]) if b[1] != a[1] else 0.0
            return (a[0] + t * (b[0] - a[0]), value)
        return cut

    pts = list(polygon)
    pts = clip(pts, lambda p: p[0] >= lon_min, at_lon(lon_min))
    pts = clip(pts, lambda p: p[0] <= lon_max, at_lon(lon_max))
    pts = clip(pts, lambda p: p[1] >= lat_min, at_lat(lat_min))
    pts = clip(pts, lambda p: p[1] <= lat_max, at_lat(lat_max))
    return pts


def _rings_match(polygon, ring):
    """True if a clipped ring covers almost the whole cell."""
    if len(ring) < 3:
        return False
    area = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        area += x1 * y2 - x2 * y1
    cell_area = 0.25  # 0.5 x 0.5 degrees
    return abs(area) / 2.0 > 0.92 * cell_area


def nepal_border():
    """Exact Nepal border as [[lat, lon], ...] for the dashboard map.

    Uses the detailed 202-point Natural Earth ring when present, so the
    drawn line follows the real shape of Nepal point by point.
    """
    return [[round(lat, 4), round(lon, 4)] for lon, lat in NEPAL_BORDER_DETAILED]


def cell_at(lat, lon, cells):
    """Return the map cell whose 0.5-degree square holds (lat, lon).

    ``cells`` are forecast cells with lat/lon centres. Returns None when
    no square holds the point (outside the forecast rectangle).
    """
    try:
        lat = float(lat); lon = float(lon)
    except (TypeError, ValueError):
        return None
    best = None
    best_dist = None
    for cell in cells:
        dist = (float(cell["lat"]) - lat) ** 2 + (float(cell["lon"]) - lon) ** 2
        if abs(float(cell["lat"]) - lat) <= 0.25 + 1e-9 and abs(float(cell["lon"]) - lon) <= 0.25 + 1e-9:
            if best_dist is None or dist < best_dist:
                best, best_dist = cell, dist
    return best


# Ring of border cells just outside Nepal (about 0.25 degrees out).
OUTSIDE_RING_STEPS = (0.5, 1.0)


def _nearest_cell(lat, lon, cells):
    best = None
    best_dist = None
    for cell in cells:
        dist = (float(cell["lat"]) - lat) ** 2 + (float(cell["lon"]) - lon) ** 2
        if best_dist is None or dist < best_dist:
            best, best_dist = cell, dist
    return best


def outside_country_name(lat, lon):
    """Name the country a point outside Nepal lies in (near the border)."""
    # Nepal's northern edge is the Himalaya line of NEPAL_POLYGON's top
    # points (first 12 vertices). North of that line is China (Tibet);
    # south and east/west of the country is India.
    north = max(lat for _lon, lat in _SIMPLE_POLYGON[:12])
    return "China (Tibet)" if lat >= north else "India"


def build_map_cells(cells, step: float = 0.5):
    """Full-rectangle display cells clipped to the Nepal shape.

    Every square of the forecast rectangle is returned once. Squares
    whose centre is in Nepal keep their own forecast data. Squares
    outside Nepal are drawn only where they touch the border, with the
    data of the nearest real cell, and flagged ``inside: False``.
    """
    real = {(round(float(c["lat"]), 2), round(float(c["lon"]), 2)): c for c in cells}
    if not real:
        return []
    lats = sorted({lat for lat, _lon in real})
    lons = sorted({lon for _lat, lon in real})
    lat_min, lat_max = min(lats) - step / 2, max(lats) + step / 2
    lon_min, lon_max = min(lons) - step / 2, max(lons) + step / 2

    out = []
    lat = lat_min + step / 2
    while lat <= lat_max + 1e-9:
        lon = lon_min + step / 2
        while lon <= lon_max + 1e-9:
            la, lo = round(lat, 2), round(lon, 2)
            ring = _clip_polygon_to_cell(
                NEPAL_POLYGON, la - step / 2, la + step / 2, lo - step / 2, lo + step / 2
            )
            ring_ll = [[round(p[1], 4), round(p[0], 4)] for p in ring]
            base = real.get((la, lo))
            if base is not None:
                item = dict(base)
                item["inside"] = True
                item["full"] = _rings_match(NEPAL_POLYGON, ring)
                item["area"] = ring_ll
                out.append(item)
            elif ring_ll:
                near = _nearest_cell(la, lo, cells)
                item = {
                    "cell_id": f"{la}_{lo}",
                    "lat": la,
                    "lon": lo,
                    "district": near.get("district"),
                    "risk_score": near.get("risk_score"),
                    "risk_band": near.get("risk_band"),
                    "wind_speed": near.get("wind_speed"),
                    "wind_dir": near.get("wind_dir"),
                    "features": near.get("features") or {},
                    "top_reasons": near.get("top_reasons") or [],
                    "inside": False,
                    "full": False,
                    "area": ring_ll,
                    "country": outside_country_name(la, lo),
                }
                out.append(item)
            lon += step
        lat += step

    # Thin outside ring: squares that touch the border from India/China.
    ring_cells = []
    for lat_r in _ring_values(lat_min + step / 2, lat_max - step / 2, step):
        for off in OUTSIDE_RING_STEPS:
            for lo in (lon_min - off, lon_max + off):
                ring_cells.append((round(lat_r, 2), round(lo, 2)))
    for lon_r in _ring_values(lon_min + step / 2, lon_max - step / 2, step):
        for off in OUTSIDE_RING_STEPS:
            for la in (lat_min - off, lat_max + off):
                ring_cells.append((round(la, 2), round(lon_r, 2)))
    keep = _threat_cells(cells)
    seen = {(c["lat"], c["lon"]) for c in out}
    for la, lo in ring_cells:
        if (la, lo) in seen or (la, lo) not in keep:
            continue
        seen.add((la, lo))
        near = _nearest_cell(la, lo, cells)
        out.append(
            {
                "cell_id": f"{la}_{lo}",
                "lat": la,
                "lon": lo,
                "district": near.get("district"),
                "risk_score": near.get("risk_score"),
                "risk_band": near.get("risk_band"),
                "wind_speed": near.get("wind_speed"),
                "wind_dir": near.get("wind_dir"),
                "features": near.get("features") or {},
                "top_reasons": near.get("top_reasons") or [],
                "inside": False,
                "outside": True,
                "full": False,
                "area": [],
                "country": outside_country_name(la, lo),
            }
        )
    return out


def _ring_values(start, stop, step):
    values = []
    value = start
    while value <= stop + 1e-9:
        values.append(round(value, 2))
        value += step
    return values


def _threat_cells(cells, cities=None):
    """Outside squares that can send smoke to a city, one per city+country.

    The ring can flag many squares for the same city. Only the
    earliest-warning square (smallest ETA) for each country and city
    stays on the map, so India and China show almost nothing unless
    smoke really can reach Nepal from there.
    """
    from . import smoke

    cities = cities if cities is not None else smoke.TARGET_CITIES
    best = {}
    for la, lo in _all_ring_cells(cells):
        near = _nearest_cell(la, lo, cells)
        if near is None:
            continue
        wind_dir = float(near.get("wind_dir") or 0.0)
        wind_speed = max(float(near.get("wind_speed") or 0.0), smoke.MIN_WIND_KMH)
        drift = smoke.drift_bearing(wind_dir)
        country = outside_country_name(la, lo)
        for city in cities:
            distance = smoke.haversine_km(la, lo, city["lat"], city["lon"])
            to_city = smoke.initial_bearing(la, lo, city["lat"], city["lon"])
            if smoke.angular_difference(drift, to_city) >= smoke.CONE_HALF_DEG:
                continue
            if distance >= smoke.MAX_RANGE_KM:
                continue
            eta = distance / wind_speed
            key = (country, city["name"])
            if key not in best or eta < best[key][0]:
                best[key] = (eta, (la, lo))
    return {spot for _eta, spot in best.values()}


def _all_ring_cells(cells, step: float = 0.5):
    """Every outside-ring square position around the forecast box."""
    real = {(round(float(c["lat"]), 2), round(float(c["lon"]), 2)) for c in cells}
    if not real:
        return []
    lats = sorted({lat for lat, _lon in real})
    lons = sorted({lon for _lat, lon in real})
    lat_min, lat_max = min(lats) - step / 2, max(lats) + step / 2
    lon_min, lon_max = min(lons) - step / 2, max(lons) + step / 2
    ring = []
    for lat_r in _ring_values(lat_min + step / 2, lat_max - step / 2, step):
        for off in OUTSIDE_RING_STEPS:
            for lo in (lon_min - off, lon_max + off):
                ring.append((round(lat_r, 2), round(lo, 2)))
    for lon_r in _ring_values(lon_min + step / 2, lon_max - step / 2, step):
        for off in OUTSIDE_RING_STEPS:
            for la in (lat_min - off, lat_max + off):
                ring.append((round(la, 2), round(lon_r, 2)))
    return ring


def outside_plumes(cells, cities=None):
    """Smoke warnings from border cells just outside Nepal.

    The smoke rule stays exactly as in ``smoke.py``; only the source
    cell sits outside the border, with the data of the nearest real
    forecast cell. The polygon is the part in India or China, so a
    fire there that would send smoke into Nepal is flagged.
    """
    from . import smoke

    cities = cities if cities is not None else smoke.TARGET_CITIES
    ring = [c for c in build_map_cells(cells) if c.get("outside")]
    plumes = []
    for cell in ring:
        wind_dir = float(cell.get("wind_dir") or 0.0)
        wind_speed = max(float(cell.get("wind_speed") or 0.0), smoke.MIN_WIND_KMH)
        drift = smoke.drift_bearing(wind_dir)
        for city in cities:
            distance = smoke.haversine_km(cell["lat"], cell["lon"], city["lat"], city["lon"])
            to_city = smoke.initial_bearing(cell["lat"], cell["lon"], city["lat"], city["lon"])
            off_axis = smoke.angular_difference(drift, to_city)
            if off_axis >= smoke.CONE_HALF_DEG or distance >= smoke.MAX_RANGE_KM:
                continue
            plumes.append(
                {
                    "cell_id": cell.get("cell_id"),
                    "lat": cell["lat"],
                    "lon": cell["lon"],
                    "district": cell.get("district"),
                    "country": cell.get("country"),
                    "source": "outside",
                    "risk_score": cell.get("risk_score"),
                    "wind_speed": round(wind_speed, 1),
                    "wind_dir": round(wind_dir, 1),
                    "drift_dir": round(drift, 1),
                    "target_city": city["name"],
                    "city_lat": city["lat"],
                    "city_lon": city["lon"],
                    "bearing_to_city": round(to_city, 1),
                    "angular_difference": round(off_axis, 1),
                    "distance_km": round(distance, 1),
                    "eta_hours": round(distance / wind_speed, 1),
                }
            )
    plumes.sort(key=lambda p: (p["eta_hours"], -float(p["risk_score"] or 0.0)))
    return plumes
