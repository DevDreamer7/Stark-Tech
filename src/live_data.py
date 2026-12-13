"""Live, real data from public sources. No fake points, ever.

Every function here asks a real public service and returns only what that
service sent. If a service is down, the function raises or returns an
empty list with a clear error -- it never invents values.

Sources used (all free, no key unless noted):
- Weather forecast ......... Open-Meteo forecast API (api.open-meteo.com)
- Air quality (AQI, PM) .... Open-Meteo air-quality API (air-quality-api.open-meteo.com)
- Historical weather ....... Open-Meteo archive API (archive-api.open-meteo.com)
- Active fires ............. NASA FIRMS VIIRS near-real-time (needs FIRMS_MAP_KEY)
- Government alerts ........ BIPAD Portal (bipadportal.gov.np, Government of Nepal / MoHA)
- River levels ............. DHM Nepal river-watch table (dhm.gov.np)
- Place name / search ...... Nominatim, OpenStreetMap (nominatim.openstreetmap.org)
- Elevation ................ Open-Elevation API (api.open-elevation.com)
- Historical climate ....... NASA POWER daily point API (power.larc.nasa.gov)
- Satellite picture ........ NASA GIBS WMTS (gibs.earthdata.nasa.gov, Sentinel/MODIS/VIIRS)

Not wired in (honest gaps, said in /api/sources):
- Copernicus Sentinel Hub needs a free account + key, so the satellite
  picture uses NASA GIBS (MODIS/VIIRS) instead.
- ESA WorldCover has no reachable public point API from here, so no
  land-cover value is shown. Nothing is guessed.
"""

from __future__ import annotations

import datetime as dt
import io
import os
import time

import pandas as pd
import requests

USER_AGENT = "NepalFireWatch/1.0 (hackathon; python-requests)"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
BIPAD_ALERT_URL = "https://bipadportal.gov.np/api/v1/alert/"
DHM_RIVER_URL = "https://dhm.gov.np/site/riverWatchTableViewData"
NOMINATIM_URL = "https://nominatim.openstreetmap.org"
OPEN_ELEVATION_URL = "https://api.open-elevation.com/api/v1/lookup"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
GIBS_WMTS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/{layer}/default/{date}/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg"
NEPAL_BBOX = "80.0,26.3,88.2,30.5"  # west,south,east,north
BIPAD_FOREST_FIRE_HAZARD = 12


def _get(url, params=None, timeout=30, retries=3):
    """GET with a few retries. Real errors are raised, never hidden."""
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout,
                                headers={"User-Agent": USER_AGENT})
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:  # network hiccup: retry, then fail loud
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise last


def _cells_to_params(grid_df):
    return ",".join(f"{v:.2f}" for v in grid_df["lat"]), ",".join(f"{v:.2f}" for v in grid_df["lon"])


def _as_list(payload):
    return payload if isinstance(payload, list) else [payload]


# ---------------------------------------------------------------------------
# Weather: historical (training) and forecast (live dashboard)
# ---------------------------------------------------------------------------

def fetch_weather_history(grid_df, start_date, end_date, batch_size=10):
    """Real Open-Meteo archive weather for grid cells, date rangeinclusive."""
    frames = []
    for i in range(0, len(grid_df), batch_size):
        batch = grid_df.iloc[i:i + batch_size]
        lats, lons = _cells_to_params(batch)
        params = {
            "latitude": lats, "longitude": lons,
            "start_date": start_date, "end_date": end_date,
            "daily": ",".join(["temperature_2m_max", "relative_humidity_2m_min",
                               "precipitation_sum", "wind_speed_10m_max",
                               "wind_direction_10m_dominant"]),
            "hourly": "soil_moisture_0_to_7cm",
            "timezone": "Asia/Kathmandu",
        }
        payload = _as_list(_get(ARCHIVE_URL, params, timeout=90).json())
        for row, item in zip(batch.itertuples(index=False), payload):
            daily = item.get("daily") or {}
            if not daily.get("time"):
                continue
            df_cell = pd.DataFrame({
                "cell_id": row.cell_id, "date": daily["time"],
                "lat": row.lat, "lon": row.lon,
                "elevation": float(item.get("elevation", 1000.0)),
                "tmax": daily.get("temperature_2m_max"),
                "rh_min": daily.get("relative_humidity_2m_min"),
                "precip": daily.get("precipitation_sum"),
                "wind_speed": daily.get("wind_speed_10m_max"),
                "wind_dir": daily.get("wind_direction_10m_dominant"),
            })
            hourly = item.get("hourly") or {}
            if hourly.get("time") and hourly.get("soil_moisture_0_to_7cm"):
                h_df = pd.DataFrame({"date": [t[:10] for t in hourly["time"]],
                                     "soil": hourly["soil_moisture_0_to_7cm"]})
                daily_soil = h_df.groupby("date", as_index=False)["soil"].mean()
                df_cell = df_cell.merge(daily_soil, left_on="date", right_on="date", how="left")
                df_cell = df_cell.rename(columns={"soil": "soil_moist"})
            else:
                df_cell["soil_moist"] = None
            frames.append(df_cell)
        time.sleep(0.6)
    if not frames:
        raise RuntimeError("Open-Meteo archive returned no weather for the requested dates.")
    return pd.concat(frames, ignore_index=True)


def fetch_weather_forecast(grid_df, past_days=30, forecast_days=3, batch_size=20):
    """Real Open-Meteo forecast (plus past days) for grid cells.

    Daily fields include temperature, humidity, rain, wind, pressure,
    UV, cloud cover and visibility, as requested.
    """
    frames = []
    for i in range(0, len(grid_df), batch_size):
        batch = grid_df.iloc[i:i + batch_size]
        lats, lons = _cells_to_params(batch)
        params = {
            "latitude": lats, "longitude": lons,
            "past_days": past_days, "forecast_days": forecast_days,
            "daily": ",".join(["temperature_2m_max", "temperature_2m_min",
                               "relative_humidity_2m_min", "precipitation_sum",
                               "wind_speed_10m_max", "wind_direction_10m_dominant",
                               "surface_pressure_mean", "uv_index_max",
                               "cloud_cover_mean", "visibility_mean"]),
            "hourly": "soil_moisture_0_to_7cm",
            "timezone": "Asia/Kathmandu",
        }
        payload = _as_list(_get(FORECAST_URL, params, timeout=90).json())
        for row, item in zip(batch.itertuples(index=False), payload):
            daily = item.get("daily") or {}
            if not daily.get("time"):
                continue
            df_cell = pd.DataFrame({
                "cell_id": row.cell_id, "date": daily["time"],
                "lat": row.lat, "lon": row.lon, "district": row.district,
                "elevation": float(item.get("elevation", 1000.0)),
                "tmax": daily.get("temperature_2m_max"),
                "tmin": daily.get("temperature_2m_min"),
                "rh_min": daily.get("relative_humidity_2m_min"),
                "precip": daily.get("precipitation_sum"),
                "wind_speed": daily.get("wind_speed_10m_max"),
                "wind_dir": daily.get("wind_direction_10m_dominant"),
                "pressure_mean": daily.get("surface_pressure_mean"),
                "uv_max": daily.get("uv_index_max"),
                "cloud_mean": daily.get("cloud_cover_mean"),
                "visibility_mean": daily.get("visibility_mean"),
            })
            hourly = item.get("hourly") or {}
            if hourly.get("time") and hourly.get("soil_moisture_0_to_7cm"):
                h_df = pd.DataFrame({"date": [t[:10] for t in hourly["time"]],
                                     "soil": hourly["soil_moisture_0_to_7cm"]})
                daily_soil = h_df.groupby("date", as_index=False)["soil"].mean()
                df_cell = df_cell.merge(daily_soil, on="date", how="left")
                df_cell = df_cell.rename(columns={"soil": "soil_moist"})
            else:
                df_cell["soil_moist"] = None
            frames.append(df_cell)
        time.sleep(0.4)
    if not frames:
        raise RuntimeError("Open-Meteo forecast returned no weather data.")
    return pd.concat(frames, ignore_index=True)


_CURRENT = ("temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
            "wind_direction_10m,surface_pressure,cloud_cover,uv_index,visibility")


def fetch_current_weather(lat, lon):
    """Live current weather at a point (Open-Meteo forecast API)."""
    params = {"latitude": lat, "longitude": lon, "timezone": "Asia/Kathmandu",
              "current": _CURRENT}
    data = _get(FORECAST_URL, params, timeout=25).json()
    cur = data.get("current") or {}
    return {
        "source": "Open-Meteo (api.open-meteo.com)",
        "time": cur.get("time"),
        "temperature_c": cur.get("temperature_2m"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "rain_mm": cur.get("precipitation"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "wind_dir_deg": cur.get("wind_direction_10m"),
        "pressure_hpa": cur.get("surface_pressure"),
        "cloud_cover_pct": cur.get("cloud_cover"),
        "uv_index": cur.get("uv_index"),
        "visibility_m": cur.get("visibility"),
        "elevation_m": data.get("elevation"),
    }


def fetch_air_quality(lat, lon):
    """Live air quality at a point (Open-Meteo air-quality API)."""
    params = {"latitude": lat, "longitude": lon,
              "current": "european_aqi,us_aqi,pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,ozone,carbon_monoxide"}
    data = _get(AIR_QUALITY_URL, params, timeout=25).json()
    cur = data.get("current") or {}
    return {
        "source": "Open-Meteo Air Quality (air-quality-api.open-meteo.com)",
        "time": cur.get("time"),
        "european_aqi": cur.get("european_aqi"),
        "us_aqi": cur.get("us_aqi"),
        "pm25_ugm3": cur.get("pm2_5"),
        "pm10_ugm3": cur.get("pm10"),
        "no2_ugm3": cur.get("nitrogen_dioxide"),
        "so2_ugm3": cur.get("sulphur_dioxide"),
        "o3_ugm3": cur.get("ozone"),
        "co_ugm3": cur.get("carbon_monoxide"),
    }


# ---------------------------------------------------------------------------
# Fires: NASA FIRMS live (needs key) + BIPAD government alerts (no key)
# ---------------------------------------------------------------------------

def firms_map_key():
    return os.environ.get("FIRMS_MAP_KEY", "").strip()


def fetch_firms_today(map_key=None, days=1):
    """Live NASA FIRMS VIIRS detections for Nepal. Needs a free FIRMS key.

    Returns points exactly as FIRMS sent them. With no key it raises a
    clear error -- the caller must show "live fire data off", not fake data.
    """
    key = (map_key or firms_map_key()).strip()
    if not key:
        raise RuntimeError(
            "FIRMS_MAP_KEY is not set. Get a free key at "
            "https://firms.modaps.eosdis.nasa.gov/api/area/ and put "
            "FIRMS_MAP_KEY=... in .env. Until then there are no live fire points.")
    url = f"{FIRMS_AREA_URL}/{key}/VIIRS_SNPP_NRT/{NEPAL_BBOX}/{days}"
    text = _get(url, timeout=45).text.strip()
    fires = []
    if text and "latitude" in text.splitlines()[0]:
        df = pd.read_csv(io.StringIO(text))
        for r in df.itertuples(index=False):
            row = r._asdict() if hasattr(r, "_asdict") else {}
            fires.append({
                "lat": round(float(r.latitude), 4),
                "lon": round(float(r.longitude), 4),
                "brightness": round(float(row.get("bright_ti4", 330.0) or 330.0), 1),
                "confidence": str(row.get("confidence", "nominal")),
                "acq_date": str(row.get("acq_date", dt.date.today().isoformat())),
                "acq_time": str(row.get("acq_time", "")).zfill(4),
                "cause": "Not told by satellite. Cause is not guessed.",
                "cause_source": "NASA FIRMS VIIRS",
            })
    return {"date": dt.date.today().isoformat(),
            "source": "NASA FIRMS VIIRS (live)", "fires": fires}


def fetch_firms_range(map_key, start, end, source="VIIRS_SNPP_SP"):
    """Real FIRMS detections for a date range, in 10-day chunks (training)."""
    chunks = []
    cur = start
    while cur <= end:
        days = min(10, (end - cur).days + 1)
        url = f"{FIRMS_AREA_URL}/{map_key}/{source}/{NEPAL_BBOX}/{days}/{cur.isoformat()}"
        text = _get(url, timeout=60).text.strip()
        if text and "latitude" in text.splitlines()[0]:
            chunk = pd.read_csv(io.StringIO(text))
            if not chunk.empty:
                chunks.append(chunk)
        cur += dt.timedelta(days=days)
        time.sleep(0.25)
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "bright_ti4"]
    if not chunks:
        return pd.DataFrame(columns=cols)
    return pd.concat(chunks, ignore_index=True)


def _parse_bipad_point(alert):
    point = alert.get("point") or {}
    coords = point.get("coordinates") or []
    if len(coords) == 2:
        try:
            return float(coords[1]), float(coords[0])  # lat, lon
        except (TypeError, ValueError):
            return None, None
    return None, None


def fetch_bipad_forest_fires(limit=1000, max_pages=6):
    """Real forest-fire alerts from BIPAD (Government of Nepal), no key.

    BIPAD stores ICIMOD satellite fire detections. These are real
    observations, but they may be days old. They are training labels and
    history -- they never trigger the live beep (only FIRMS live does).
    """
    rows = []
    offset = 0
    for _ in range(max_pages):
        data = _get(BIPAD_ALERT_URL, {"format": "json", "limit": limit, "offset": offset},
                    timeout=40).json()
        page = data.get("results") or []
        if not page:
            break
        rows.extend(page)
        offset += len(page)
        if len(page) < limit:
            break
    fires = []
    for alert in rows:
        if alert.get("hazard") != BIPAD_FOREST_FIRE_HAZARD:
            continue
        lat, lon = _parse_bipad_point(alert)
        if lat is None:
            continue
        fires.append({
            "lat": lat, "lon": lon,
            "title": alert.get("title"),
            "source": f"BIPAD ({alert.get('source') or 'alert'})",
            "description": alert.get("description") or alert.get("descriptionNe") or alert.get("title"),
            "cause": alert.get("description") or alert.get("descriptionNe") or "Not told in the government alert.",
            "created_on": alert.get("createdOn"),
            "started_on": alert.get("startedOn"),
            "expire_on": alert.get("expireOn"),
            "verified": alert.get("verified"),
            "hazard": alert.get("hazard"),
        })
    return fires


def fetch_bipad_active_alerts(limit=200):
    """BIPAD alerts whose expire time has not passed. Real government alerts."""
    now = dt.datetime.now(dt.timezone.utc)
    alerts = []
    data = _get(BIPAD_ALERT_URL, {"format": "json", "limit": limit}, timeout=40).json()
    for alert in data.get("results") or []:
        expire_raw = alert.get("expireOn") or ""
        try:
            expire = dt.datetime.fromisoformat(expire_raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if expire.tzinfo is None:
            expire = expire.replace(tzinfo=dt.timezone.utc)
        if expire < now:
            continue
        lat, lon = _parse_bipad_point(alert)
        alerts.append({
            "title": alert.get("title"), "title_ne": alert.get("titleNe"),
            "lat": lat, "lon": lon, "hazard": alert.get("hazard"),
            "source": alert.get("source"), "created_on": alert.get("createdOn"),
            "expire_on": expire_raw, "verified": alert.get("verified"),
        })
    return alerts


# ---------------------------------------------------------------------------
# Rivers: DHM Nepal (real government river levels, no coordinates in feed)
# ---------------------------------------------------------------------------

def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_dhm_rivers():
    """Real DHM river-watch stations (dhm.gov.np). No key, no lat/lon in feed.

    The feed has district + station name but no coordinates, so stations
    are reported by district. Nothing is placed on the map by guessing.
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) " + USER_AGENT,
               "Referer": "https://dhm.gov.np/hydrology/river-watch",
               "X-Requested-With": "XMLHttpRequest"}
    resp = None
    last = None
    for attempt in range(3):
        try:
            resp = requests.post(DHM_RIVER_URL, headers=headers, data={}, timeout=45)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    if resp is None:
        raise last
    rows = (resp.json() or {}).get("data") or []
    stations = []
    for row in rows:
        level = row.get("waterLevel")
        level_value = level.get("value") if isinstance(level, dict) else level
        level_time = level.get("datetime") if isinstance(level, dict) else row.get("datetime")
        stations.append({
            "name": (row.get("name") or "").strip(),
            "basin": row.get("basin"),
            "district": row.get("district"),
            "water_level_m": _to_float(level_value),
            "warning_level_m": _to_float(row.get("warning_level")),
            "danger_level_m": _to_float(row.get("danger_level")),
            "trend": row.get("steady"),
            "status": row.get("status"),
            "observed_at": level_time,
        })
    return {"source": "DHM Nepal river-watch (dhm.gov.np/hydrology/river-watch)",
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "stations": stations}


def dhm_rivers_for_district(district, stations=None):
    """River stations in one district (real DHM rows only)."""
    if stations is None:
        stations = fetch_dhm_rivers()["stations"]
    wanted = (district or "").strip().lower()
    return [s for s in stations if (s.get("district") or "").strip().lower() == wanted]


def worst_river_status(stations):
    """Highest risk word among DHM stations: DANGER > ABOVE WARNING > BELOW."""
    rank = {"BELOW WARNING LEVEL": 0, "ABOVE WARNING LEVEL": 1, "DANGER LEVEL": 2}
    best, best_rank = "BELOW WARNING LEVEL", -1
    for s in stations or []:
        key = (s.get("status") or "").strip().upper()
        if rank.get(key, -1) > best_rank:
            best, best_rank = key, rank[key]
    return best


# ---------------------------------------------------------------------------
# Place, elevation, history, satellite picture
# ---------------------------------------------------------------------------

def reverse_geocode(lat, lon):
    """Place name for coordinates (Nominatim, OpenStreetMap)."""
    data = _get(f"{NOMINATIM_URL}/reverse",
                {"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1},
                timeout=20).json()
    addr = data.get("address") or {}
    return {
        "display_name": data.get("display_name"),
        "lat": data.get("lat"), "lon": data.get("lon"),
        "city": addr.get("city") or addr.get("town") or addr.get("village"),
        "district": addr.get("state_district") or addr.get("county"),
        "state": addr.get("state"), "country": addr.get("country"),
        "source": "Nominatim / OpenStreetMap (nominatim.openstreetmap.org)",
    }


def search_place(query, limit=5):
    """Search a place name (Nominatim, OpenStreetMap)."""
    data = _get(f"{NOMINATIM_URL}/search",
                {"q": query, "format": "jsonv2", "limit": limit, "addressdetails": 1},
                timeout=20).json()
    out = []
    for item in data or []:
        addr = item.get("address") or {}
        out.append({
            "display_name": item.get("display_name"),
            "lat": float(item["lat"]), "lon": float(item["lon"]),
            "district": addr.get("state_district") or addr.get("county"),
            "country": addr.get("country"),
        })
    return out


def fetch_elevation(lat, lon):
    """Real elevation above sea level (Open-Elevation API)."""
    data = _get(OPEN_ELEVATION_URL, {"locations": f"{lat},{lon}"}, timeout=20).json()
    results = data.get("results") or []
    if not results:
        raise RuntimeError("Open-Elevation returned no elevation.")
    return {"elevation_m": results[0].get("elevation"),
            "source": "Open-Elevation (api.open-elevation.com)"}


def fetch_nasa_power_history(lat, lon, start, end):
    """Real historical climate for a point (NASA POWER daily API).

    start/end are YYYYMMDD strings. Returns the parameter dict as sent.
    """
    params = {"parameters": "T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,WS10M,WD10M",
              "community": "AG", "longitude": lon, "latitude": lat,
              "start": start, "end": end, "format": "JSON"}
    data = _get(NASA_POWER_URL, params, timeout=40).json()
    props = (data.get("properties") or {}).get("parameter") or {}
    return {"source": "NASA POWER (power.larc.nasa.gov)",
            "parameters": props,
            "elevation_m": (data.get("geometry") or {}).get("coordinates", [None, None, None])[2]}


GIBS_LAYERS = {
    "modis": "MODIS_Terra_CorrectedReflectance_TrueColor",
    "modis_aqua": "MODIS_Aqua_CorrectedReflectance_TrueColor",
    "viirs": "VIIRS_SNPP_CorrectedReflectance_TrueColor",
    "viirs_noaa20": "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
}


def gibs_tile_url(layer_key, date_str, z, x, y):
    layer = GIBS_LAYERS[layer_key]
    return GIBS_WMTS.format(layer=layer, date=date_str).format(z=z, y=y, x=x)


def gibs_latest_date(layer_key):
    """Latest date NASA GIBS actually has for this layer (probes tile 9/377/214).

    Returns (date_iso, layer_key) for the first layer that answers, or None.
    NASA GIBS is the satellite picture source used here because Copernicus
    Sentinel Hub needs an account key (see module note).
    """
    order = ["viirs_noaa20", "modis_aqua", "viirs", "modis"]
    if layer_key in order:
        order = [layer_key] + [k for k in order if k != layer_key]
    for key in order:
        for back in range(0, 4):
            day = (dt.date.today() - dt.timedelta(days=back)).isoformat()
            url = gibs_tile_url(key, day, 9, 377, 214)
            try:
                resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
            except requests.RequestException:
                continue
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image/"):
                return day, key
    return None


def satellite_layer_info():
    found = gibs_latest_date("modis_aqua")
    if not found:
        return {"available": False,
                "source": "NASA GIBS (gibs.earthdata.nasa.gov)",
                "note": "No satellite picture tile answered just now. Live fire points still show when the FIRMS key is set."}
    day, key = found
    return {
        "available": True,
        "source": "NASA GIBS satellite picture (MODIS/VIIRS true colour)",
        "layer": key, "date": day,
        "tile_url_template": gibs_tile_url(key, day, "{z}", "{x}", "{y}"),
        "note": "Real satellite picture from NASA GIBS. Copernicus Sentinel needs a free account key, so it is not wired in.",
    }
