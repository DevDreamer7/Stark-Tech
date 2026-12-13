"""Rule-based smoke-drift engine.

For every high-risk grid cell, check if the forecast wind would carry the
smoke towards a target city, and estimate arrival time.

All wind data uses the meteorological convention: ``wind_dir`` is the
direction the wind comes FROM, in degrees from north (clockwise).
"""

from __future__ import annotations

from math import asin, atan2, cos, degrees, radians, sin, sqrt

EARTH_RADIUS_KM = 6371.0

# Half width of the plume cone, in degrees of bearing.
CONE_HALF_DEG = 45.0
# Maximum realistic drift distance, in km.
MAX_RANGE_KM = 300.0
# Minimum wind speed used in the ETA, so we never divide by zero.
MIN_WIND_KMH = 1.0

TARGET_CITIES = [
    {"name": "Kathmandu", "lat": 27.7172, "lon": 85.3240},
    {"name": "Birgunj", "lat": 27.0104, "lon": 84.8770},
    {"name": "Biratnagar", "lat": 26.4525, "lon": 87.2718},
    {"name": "Nepalgunj", "lat": 28.0500, "lon": 81.6167},
    {"name": "Butwal", "lat": 27.7006, "lon": 83.4484},
]


def drift_bearing(wind_dir: float) -> float:
    """Return the compass bearing the smoke drifts towards.

    Weather reports the direction the wind comes FROM, so smoke moves to
    the opposite side: (wind_dir + 180) mod 360.
    """
    return (float(wind_dir) + 180.0) % 360.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points, in km."""
    phi1, phi2 = radians(lat1), radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = radians(lon2 - lon1)
    a = sin(d_phi / 2.0) ** 2 + cos(phi1) * cos(phi2) * sin(d_lambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * atan2(sqrt(a), sqrt(max(0.0, 1.0 - a)))


def initial_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing from point 1 to point 2, degrees from north."""
    phi1, phi2 = radians(lat1), radians(lat2)
    d_lambda = radians(lon2 - lon1)
    y = sin(d_lambda) * cos(phi2)
    x = cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(d_lambda)
    return (degrees(atan2(y, x)) + 360.0) % 360.0


def angular_difference(bearing_a: float, bearing_b: float) -> float:
    """Smallest angle between two bearings, 0..180 degrees."""
    raw = abs((float(bearing_a) - float(bearing_b)) % 360.0)
    return min(raw, 360.0 - raw)


def compute_plumes(cells, cities=None, cone_half_deg=CONE_HALF_DEG, max_range_km=MAX_RANGE_KM):
    """Return the smoke plumes that a list of grid cells would create.

    Only cells with ``risk_band == "high"`` are considered. A plume is
    flagged when the drift bearing is inside the city cone and the city is
    within range.
    """
    cities = cities if cities is not None else TARGET_CITIES
    plumes = []

    for cell in cells:
        if cell.get("risk_band") != "high":
            continue

        wind_dir = float(cell.get("wind_dir", 0.0))
        wind_speed = max(float(cell.get("wind_speed", 0.0)), MIN_WIND_KMH)
        drift = drift_bearing(wind_dir)

        for city in cities:
            distance = haversine_km(cell["lat"], cell["lon"], city["lat"], city["lon"])
            to_city = initial_bearing(cell["lat"], cell["lon"], city["lat"], city["lon"])
            off_axis = angular_difference(drift, to_city)

            if off_axis >= cone_half_deg or distance >= max_range_km:
                continue

            plumes.append(
                {
                    "cell_id": cell.get("cell_id"),
                    "lat": cell["lat"],
                    "lon": cell["lon"],
                    "district": cell.get("district"),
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
