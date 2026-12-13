"""Flask JSON API and static dashboard for the Nepal fire and smoke watch.

Data (all real, no fake points):
- forecast_risk.json + fires_today.json + metrics.json are written by
  src/predict_forecast.py from live Open-Meteo weather and live NASA
  FIRMS fires. Without a FIRMS key the fire file is honestly empty.
- Live point data (weather now, air quality, rivers, government alerts,
  place search, elevation, satellite picture) is fetched on request
  from the public services in src/live_data.py. See GET /api/sources.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from src import alerts, chat, grid, live_data, live_sources, locate, smoke, speak

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

def _load_env_file():
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip())


_load_env_file()

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.json.ensure_ascii = False

_cache = {}
_map_cache = {}
_river_cache = {"at": 0.0, "data": None}


def fires_payload():
    """Fire points plus a plain flag: are they live satellite fires?"""
    try:
        payload = load_json("fires_today.json")
    except FileNotFoundError:
        return {"date": None, "source": None, "fires": [], "is_real": False}
    payload = dict(payload)
    payload["is_real"] = locate.is_real_fire_source(payload.get("source"), payload.get("date"))
    return payload


def load_json(name: str):
    """Read a data file, cached until the file changes on disk."""
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(name)
    mtime = path.stat().st_mtime
    cached = _cache.get(name)
    if cached and cached[0] == mtime:
        return cached[1]
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    _cache[name] = (mtime, data)
    return data


def forecast_days():
    data = load_json("forecast_risk.json")
    days = data.get("days") or []
    if not days:
        raise ValueError("forecast_risk.json has no days")
    return data, days


def parse_day():
    days = forecast_days()[1]
    valid = {int(d.get("day_offset", i)) for i, d in enumerate(days)}
    raw = request.args.get("day", "0")
    try:
        day = int(raw)
    except (TypeError, ValueError):
        day = -1
    if day not in valid:
        return None
    return day


def day_payload(day_number):
    data, days = forecast_days()
    for day in days:
        if int(day.get("day_offset", -1)) == day_number:
            return data, day
    return data, days[0]


def map_cells(day):
    """Cells clipped to the Nepal border, plus a thin border ring.

    The forecast file holds only the 90 cells whose centres fall in
    Nepal, so corner squares of the rectangle are missing. This fills
    the whole rectangle from the nearest real cell and clips each
    square to the country border, so the grid has no gaps and no
    square sticks out past the border. A thin ring outside the border
    (India / China side) borrows the nearest cell data, so a fire
    there is visible and its smoke warning still works.
    """
    key = (day.get("day_offset"), day.get("date"))
    stamp = None
    try:
        stamp = (DATA_DIR / "forecast_risk.json").stat().st_mtime
    except OSError:
        pass
    hit = _map_cache.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    cells = grid.build_map_cells(day.get("cells", []))
    _map_cache[key] = (stamp, cells)
    return cells


def plumes_for(day):
    return smoke.compute_plumes(day.get("cells", []))


def parse_latlon():
    try:
        lat = float(request.args.get("lat")); lon = float(request.args.get("lon"))
    except (TypeError, ValueError):
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None, None
    return lat, lon


def bad_latlon():
    return jsonify({"error": "lat and lon are required and must be valid numbers"}), 400


def upstream_error(what, exc):
    return jsonify({"error": f"{what} is down right now: {exc}", "source": what}), 502


def rivers_for_district(district):
    now = time.time()
    if _river_cache["data"] is None or now - _river_cache["at"] > 600:
        _river_cache["data"] = live_data.fetch_dhm_rivers()
        _river_cache["at"] = now
    stations = _river_cache["data"]["stations"]
    return live_data.dhm_rivers_for_district(district, stations)


@app.errorhandler(FileNotFoundError)
def missing_file(error):
    return (
        jsonify({"error": "data file not found", "file": str(error), "data_dir": str(DATA_DIR)}),
        503,
    )


@app.errorhandler(ValueError)
def bad_data(error):
    return jsonify({"error": "bad data", "detail": str(error)}), 500


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/risk")
def api_risk():
    day_number = parse_day()
    if day_number is None:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400
    data, day = day_payload(day_number)
    return jsonify(
        {
            "generated_at": data.get("generated_at"),
            "source": data.get("source") or "Open-Meteo forecast (see /api/sources)",
            "day_offset": day.get("day_offset"),
            "date": day.get("date"),
            "cells": map_cells(day),
            "cell_step": 0.5,
            "border": grid.nepal_border(),
            "threats": grid.outside_plumes(day.get("cells", [])),
        }
    )


@app.get("/api/fires")
def api_fires():
    return jsonify(fires_payload())


@app.get("/api/wind")
def api_wind():
    day_number = parse_day()
    if day_number is None:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400
    _, day = day_payload(day_number)
    vectors = [
        {
            "cell_id": cell.get("cell_id"),
            "lat": cell["lat"],
            "lon": cell["lon"],
            "district": cell.get("district"),
            "wind_speed": cell.get("wind_speed"),
            "wind_dir": cell.get("wind_dir"),
            "drift_dir": round(smoke.drift_bearing(cell.get("wind_dir", 0.0)), 1),
        }
        for cell in map_cells(day)
        if cell.get("inside")
    ]
    return jsonify({"day_offset": day.get("day_offset"), "date": day.get("date"), "vectors": vectors})


@app.get("/api/smoke")
def api_smoke():
    day_number = parse_day()
    if day_number is None:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400
    _, day = day_payload(day_number)
    return jsonify(
        {
            "day_offset": day.get("day_offset"),
            "date": day.get("date"),
            "cone_half_deg": smoke.CONE_HALF_DEG,
            "max_range_km": smoke.MAX_RANGE_KM,
            "plumes": plumes_for(day) + grid.outside_plumes(day.get("cells", [])),
        }
    )


@app.get("/api/alert")
def api_alert():
    day_number = parse_day()
    if day_number is None:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400
    _, day = day_payload(day_number)
    return jsonify(alerts.compose_alert(day, plumes_for(day)))


@app.get("/api/mylocation")
def api_mylocation():
    """Rough place from the visitor IP. GPS in the browser is the real tool.

    The IP is used once for this lookup and is never saved or shown.
    Localhost and private addresses have no public place, so the answer
    says so plainly and the page can ask the browser GPS instead.
    """
    ip = request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or ""
    place = locate.place_from_ip(ip)
    if place is None:
        return jsonify({"ok": False, "source": "ip", "message": "This computer has no public IP place. Use the GPS button or pick your place."}), 200
    return jsonify({"ok": True, "source": "ip", **place})


@app.post("/api/nearby")
def api_nearby():
    """Fire, risk and smoke danger for one user point (GPS or picked place).

    Body: {"lat": ..., "lon": ..., "day": 0}. Works for any point in or
    near Nepal. Points far outside the forecast simply get no fire data.
    """
    body = request.get_json(silent=True) or {}
    try:
        lat = float(body.get("lat")); lon = float(body.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"error": "lat and lon are required"}), 400
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return jsonify({"error": "lat and lon are out of range"}), 400
    try:
        day_number = int(body.get("day", 0))
    except (TypeError, ValueError):
        day_number = 0
    valid = {int(d.get("day_offset", i)) for i, d in enumerate(forecast_days()[1])}
    if day_number not in valid:
        day_number = 0
    _, day = day_payload(day_number)
    cells = day.get("cells", [])
    fp = fires_payload()
    fires = fp.get("fires", []) if fp.get("is_real") else []
    plumes = plumes_for(day)
    info = locate.nearby_report(lat, lon, cells, fires, plumes,
                                 fires_source=fp.get("source"), fires_date=fp.get("date"))
    info["day"] = day_number
    info["date"] = day.get("date")
    live = {}
    try:
        live["weather_now"] = live_data.fetch_current_weather(lat, lon)
    except Exception as exc:
        live["weather_now"] = None
        live["weather_error"] = str(exc)
    try:
        live["air_quality"] = live_data.fetch_air_quality(lat, lon)
    except Exception as exc:
        live["air_quality"] = None
        live["air_error"] = str(exc)
    try:
        live["elevation"] = live_data.fetch_elevation(lat, lon)
    except Exception:
        live["elevation"] = None
    try:
        live["place"] = live_data.reverse_geocode(lat, lon)
    except Exception:
        live["place"] = None
    try:
        district = info.get("district") or info.get("nearest_district")
        stations = rivers_for_district(district) if district else []
        live["rivers"] = {
            "source": "DHM Nepal river-watch (dhm.gov.np)",
            "district": district,
            "stations": stations,
            "worst_status": live_data.worst_river_status(stations) if stations else None,
            "note": "DHM feed has no station coordinates, so rivers are listed by district, not pinned on the map." if stations else "No DHM river station reports for this district right now.",
        }
    except Exception as exc:
        live["rivers"] = None
        live["river_error"] = str(exc)
    info["live"] = live
    return jsonify(info)



@app.get("/api/sources")
def api_sources():
    firms_ready = bool(live_data.firms_map_key())
    satellite = live_data.satellite_layer_info()
    return jsonify({
        "sources": live_sources.source_list(firms_ready),
        "firms_key_set": firms_ready,
        "firms_note": None if firms_ready else live_sources.needs_firms_key(),
        "satellite": satellite,
    })


@app.get("/api/weather-now")
def api_weather_now():
    lat, lon = parse_latlon()
    if lat is None:
        return bad_latlon()
    try:
        return jsonify(live_data.fetch_current_weather(lat, lon))
    except Exception as exc:
        return upstream_error("Open-Meteo weather", exc)


@app.get("/api/air-quality")
def api_air_quality():
    lat, lon = parse_latlon()
    if lat is None:
        return bad_latlon()
    try:
        return jsonify(live_data.fetch_air_quality(lat, lon))
    except Exception as exc:
        return upstream_error("Open-Meteo air quality", exc)


@app.get("/api/place")
def api_place():
    q = (request.args.get("q") or "").strip()
    if q:
        try:
            return jsonify({"query": q, "results": live_data.search_place(q),
                            "source": "Nominatim / OpenStreetMap (nominatim.openstreetmap.org)"})
        except Exception as exc:
            return upstream_error("Nominatim place search", exc)
    lat, lon = parse_latlon()
    if lat is None:
        return bad_latlon()
    try:
        return jsonify(live_data.reverse_geocode(lat, lon))
    except Exception as exc:
        return upstream_error("Nominatim place lookup", exc)


@app.get("/api/elevation")
def api_elevation():
    lat, lon = parse_latlon()
    if lat is None:
        return bad_latlon()
    try:
        return jsonify(live_data.fetch_elevation(lat, lon))
    except Exception as exc:
        return upstream_error("Open-Elevation", exc)


@app.get("/api/history")
def api_history():
    lat, lon = parse_latlon()
    if lat is None:
        return bad_latlon()
    start = (request.args.get("start") or "").replace("-", "")
    end = (request.args.get("end") or "").replace("-", "")
    if len(start) != 8 or len(end) != 8 or not start.isdigit() or not end.isdigit():
        return jsonify({"error": "start and end are required as YYYYMMDD"}), 400
    try:
        return jsonify(live_data.fetch_nasa_power_history(lat, lon, start, end))
    except Exception as exc:
        return upstream_error("NASA POWER history", exc)


@app.get("/api/alerts-gov")
def api_alerts_gov():
    out = {"source": "BIPAD Portal (bipadportal.gov.np, Government of Nepal) + DHM (dhm.gov.np)"}
    try:
        out["active"] = live_data.fetch_bipad_active_alerts(limit=200)
    except Exception as exc:
        out["active"] = []
        out["active_error"] = str(exc)
    district = (request.args.get("district") or "").strip()
    try:
        now = time.time()
        if _river_cache["data"] is None or now - _river_cache["at"] > 600:
            _river_cache["data"] = live_data.fetch_dhm_rivers()
            _river_cache["at"] = now
        stations = _river_cache["data"]["stations"]
        if district:
            stations = [s for s in stations
                        if (s.get("district") or "").strip().lower() == district.lower()]
        out["rivers"] = stations
        out["rivers_total"] = len(stations)
        if district:
            out["worst_status"] = live_data.worst_river_status(stations)
        out["fetched_at"] = _river_cache["data"].get("fetched_at")
    except Exception as exc:
        out["rivers"] = []
        out["river_error"] = str(exc)
    out["note"] = "Expired alerts are dropped. DHM feed has no station coordinates, so rivers are by district."
    return jsonify(out)


@app.get("/api/satellite")
def api_satellite():
    return jsonify(live_data.satellite_layer_info())



@app.get("/api/metrics")
def api_metrics():
    return jsonify(load_json("metrics.json"))


@app.get("/api/chat")
def api_chat_status():
    return jsonify(
        {
            "configured": chat.is_configured(),
            "model": chat.model_name(),
            "hint": chat.key_hint(),
        }
    )


@app.post("/api/speech")
def api_speech():
    """Make clear MP3 speech for a chat answer, in the chosen language."""
    body = request.get_json(silent=True) or {}
    text = str(body.get("text") or "")
    if not text.strip():
        return jsonify({"error": "text is required"}), 400
    try:
        audio = speak.synthesize(text, body.get("language"))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        return (
            jsonify(
                {
                    "error": "The clear voice could not be made. The browser voice will be used.",
                    "fallback": True,
                }
            ),
            502,
        )
    return Response(
        audio,
        mimetype="audio/mpeg",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/api/chat/key")
def api_chat_key():
    """Save a Gemini key typed in the dashboard into the local .env file."""
    body = request.get_json(silent=True) or {}
    key = str(body.get("key") or "").strip()
    if not key:
        return jsonify({"error": "Paste the key first."}), 400
    if len(key) < 20 or any(ch.isspace() for ch in key):
        return jsonify({"error": "That does not look like a Gemini key. It starts with AIza."}), 400
    try:
        chat.save_api_key(key)
    except OSError:
        return jsonify({"error": "Could not write .env in the project folder."}), 500
    return jsonify({"configured": chat.is_configured(), "model": chat.model_name(), "hint": chat.key_hint()})


@app.post("/api/chat")
def api_chat():
    body = request.get_json(silent=True) or {}
    message = str(body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    try:
        day_number = int(body.get("day", 0))
    except (TypeError, ValueError):
        day_number = 0
    valid = {int(d.get("day_offset", i)) for i, d in enumerate(forecast_days()[1])}
    if day_number not in valid:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400

    if not chat.is_configured():
        return (
            jsonify(
                {
                    "error": "Chat needs a Gemini API key.",
                    "configured": False,
                    "setup": "Paste your key in the key box under the chat. Get a free key at https://aistudio.google.com/apikey",
                }
            ),
            503,
        )

    _, day = day_payload(day_number)
    selected = None
    cell_id = body.get("cell_id")
    if cell_id:
        selected = next((c for c in day.get("cells", []) if c.get("cell_id") == cell_id), None)

    plumes = plumes_for(day)
    _fp = fires_payload()
    fires = _fp.get("fires", []) if _fp.get("is_real") else []
    try:
        metrics = load_json("metrics.json")
    except FileNotFoundError:
        metrics = {}

    context = chat.build_context(
        day=day,
        plumes=plumes,
        alert=alerts.compose_alert(day, plumes),
        metrics=metrics,
        fires=fires,
        selected=selected,
    )
    if body.get("stream"):
        def events():
            parts = []
            try:
                for chunk_text in chat.stream_ask(message, context, body.get("history"), language=body.get("language")):
                    parts.append(chunk_text)
                    yield chunk_text
            except chat.ChatError as error:
                yield "\x00ERROR: " + str(error)
                return
            yield "\x00DONE:" + chat.model_name()

        return Response(
            stream_with_context(events()),
            mimetype="text/plain; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        reply, model = chat.ask(message, context, body.get("history"), language=body.get("language"))
    except chat.ChatError as error:
        return jsonify({"error": str(error)}), 502
    return jsonify({"reply": reply, "model": model, "day": day_number, "date": day.get("date")})


if __name__ == "__main__":
    print("Nepal Fire & Smoke Watch -> http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
