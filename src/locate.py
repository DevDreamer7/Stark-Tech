"""User place help: rough IP place and nearby fire/smoke danger.

GPS in the browser is the true location. The IP lookup below is only a
rough fallback (it finds the city where the internet provider sits, not
the person). The IP is used once for that lookup and is never saved.
"""

from __future__ import annotations

import ipaddress
import json
import datetime as _dt
import urllib.request

from . import grid, smoke

# A fire within this distance is "near you" and triggers the beep alert.
NEAR_FIRE_KM = 30.0
# Smoke can drift up to this far (same rule as smoke.py).
SMOKE_RANGE_KM = smoke.MAX_RANGE_KM

# Words that mean the fire points are NOT live satellite detections.
_NOT_REAL_WORDS = ("mock", "cached", "fallback", "synthetic", "demo", "fake", "test data", "not available")


def is_real_fire_source(source, date_str=None) -> bool:
    """True only for live FIRMS satellite data from today or yesterday.

    Demo, mock and cached fallback points must never trigger the beep.
    """
    text = str(source or "").lower()
    if "firms" not in text:
        return False
    if any(word in text for word in _NOT_REAL_WORDS):
        return False
    if date_str:
        try:
            got = _dt.date.fromisoformat(str(date_str)[:10])
        except ValueError:
            return False
        age = (_dt.date.today() - got).days
        if age < 0 or age > 1:
            return False
    return True


def is_public_ip(ip: str) -> bool:
    """True only for a real public address. Home and office IPs are not public."""
    try:
        addr = ipaddress.ip_address((ip or "").strip())
    except ValueError:
        return False
    return addr.is_global


def place_from_ip(ip: str):
    """Rough place for a public IP, or None. No key is needed.

    Uses ip-api.com (free, no key). Returns city, country and lat/lon.
    The IP itself is never returned, saved or logged.
    """
    if not is_public_ip(ip):
        return None
    url = f"http://ip-api.com/json/{ip.strip()}?fields=status,country,regionName,city,lat,lon"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "NepalFireWatch/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if data.get("status") != "success":
        return None
    try:
        lat = float(data["lat"]); lon = float(data["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "city": data.get("city") or "",
        "region": data.get("regionName") or "",
        "country": data.get("country") or "",
        "district": grid.nearest_district(lat, lon),
    }


def _nearest_fire(lat, lon, fires):
    best = None
    best_dist = None
    for fire in fires or []:
        try:
            f_lat = float(fire["lat"]); f_lon = float(fire["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        dist = smoke.haversine_km(lat, lon, f_lat, f_lon)
        if best_dist is None or dist < best_dist:
            best, best_dist = {"lat": f_lat, "lon": f_lon}, dist
    return best, best_dist


def _smoke_to_point(lat, lon, plumes):
    """Earliest arriving smoke plume that can reach this point."""
    best = None
    for plume in plumes or []:
        wind_dir = float(plume.get("wind_dir") or 0.0)
        wind_speed = max(float(plume.get("wind_speed") or 0.0), smoke.MIN_WIND_KMH)
        drift = smoke.drift_bearing(wind_dir)
        distance = smoke.haversine_km(float(plume["lat"]), float(plume["lon"]), lat, lon)
        to_point = smoke.initial_bearing(float(plume["lat"]), float(plume["lon"]), lat, lon)
        if smoke.angular_difference(drift, to_point) >= smoke.CONE_HALF_DEG:
            continue
        if distance >= SMOKE_RANGE_KM or distance <= 0:
            continue
        eta = distance / wind_speed
        if best is None or eta < best["eta_hours"]:
            best = {
                "from_district": plume.get("district"),
                "from_cell": plume.get("cell_id"),
                "distance_km": round(distance, 1),
                "eta_hours": round(eta, 1),
            }
    return best


def nearby_report(lat, lon, cells, fires, plumes, fires_source=None, fires_date=None):
    """Danger report for one point: nearest REAL fire, risk square, smoke.

    The beep (``alert`` / ``beep``) fires ONLY for a live satellite fire
    within NEAR_FIRE_KM. Mock, cached or fallback points never beep.
    Predicted smoke (no real fire) is shown calmly, with no beep.
    """
    lat = float(lat); lon = float(lon)
    files_real = is_real_fire_source(fires_source, fires_date)
    real_fires = list(fires or []) if files_real else []
    district = grid.nearest_district(lat, lon)
    cell = grid.cell_at(lat, lon, cells) if cells else None
    fire, fire_dist = _nearest_fire(lat, lon, real_fires)
    smoke_info = _smoke_to_point(lat, lon, plumes)
    in_nepal = grid.point_in_polygon(lon, lat, grid.NEPAL_POLYGON)

    band = cell.get("risk_band") if cell else None
    if fire_dist is not None and fire_dist <= NEAR_FIRE_KM:
        level = "fire-near"
    elif smoke_info:
        level = "smoke-coming"
    elif band == "high":
        level = "high-risk"
    elif band == "medium":
        level = "careful"
    else:
        level = "safe"

    return {
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "district": (cell or {}).get("district") or district,
        "nearest_district": district,
        "in_nepal": bool(in_nepal),
        "cell_id": cell.get("cell_id") if cell else None,
        "risk_band": band,
        "risk_score": cell.get("risk_score") if cell else None,
        "nearest_fire": fire,
        "nearest_fire_km": round(fire_dist, 1) if fire_dist is not None else None,
        "fires_real": bool(files_real),
        "fires_source": fires_source,
        "beep": level == "fire-near",
        "fires_near_30km": sum(
            1 for f in real_fires
            if smoke.haversine_km(lat, lon, float(f["lat"]), float(f["lon"])) <= NEAR_FIRE_KM
        ),
        "smoke": smoke_info,
        "level": level,
        "alert": level == "fire-near",
        "stay_inside": level == "fire-near",
    }
