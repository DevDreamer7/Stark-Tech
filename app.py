"""Flask JSON API and static dashboard for the Nepal fire and smoke watch.

Reads the shared data contract from ``data/``:
  forecast_risk.json, fires_today.json, metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from src import alerts, chat, smoke, speak

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.json.ensure_ascii = False

_cache = {}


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


def plumes_for(day):
    return smoke.compute_plumes(day.get("cells", []))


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
            "day_offset": day.get("day_offset"),
            "date": day.get("date"),
            "cells": day.get("cells", []),
        }
    )


@app.get("/api/fires")
def api_fires():
    return jsonify(load_json("fires_today.json"))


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
        for cell in day.get("cells", [])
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
            "plumes": plumes_for(day),
        }
    )


@app.get("/api/alert")
def api_alert():
    day_number = parse_day()
    if day_number is None:
        return jsonify({"error": "day must be 0, 1 or 2"}), 400
    _, day = day_payload(day_number)
    return jsonify(alerts.compose_alert(day, plumes_for(day)))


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
    try:
        fires = load_json("fires_today.json").get("fires", [])
    except FileNotFoundError:
        fires = []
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
