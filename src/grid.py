"""Generate the 0.5-degree Nepal grid and map each cell to its nearest district."""

from __future__ import annotations

import pathlib
import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

# Simplified national boundary polygon (lon, lat), aligned with fire-watch/index.html
NEPAL_POLYGON = [
    (80.05, 28.83), (80.65, 29.55), (81.00, 30.40), (81.90, 30.20), (82.50, 30.15),
    (83.30, 29.75), (84.00, 29.40), (84.80, 29.05), (85.50, 28.60), (86.20, 28.32),
    (86.50, 28.15), (87.20, 28.00), (88.00, 27.95), (88.17, 27.90), (87.90, 27.35),
    (87.50, 26.80), (86.90, 26.55), (86.50, 26.45), (85.80, 26.60), (85.00, 26.65),
    (84.30, 26.85), (84.00, 27.00), (83.20, 27.25), (82.50, 27.50), (81.80, 27.80),
    (81.50, 27.90), (80.80, 28.30), (80.50, 28.60),
]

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
