"""Gemini chat over the forecast data.

The question, the current day of the forecast, the smoke plumes, the SMS
alert and the model metrics all go into the prompt. The model only sees
these numbers, so it cannot invent data that is not in ``data/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_S = (5, 60)
MAX_HISTORY = 4
MAX_QUESTION_CHARS = 1500

SYSTEM_INSTRUCTION = (
    "You are the assistant inside 'Nepal Fire & Smoke Watch', a dashboard for "
    "forest fire risk and smoke drift in Nepal. You get a DATA block with the "
    "current forecast. Answer only from that block, and always give a helpful answer. "
    "DISTRICT RULE: give a normal answer for every district the user names. Use the DISTRICTS "
    "block: each district has a worst square score, band, wind, rain, fires today and a smoke "
    "note. If a district has low risk, no fire today and no smoke drift, say so in plain words: "
    "risk is low, no fire was found there today, no smoke is coming; then give its score, wind "
    "and rain, and finish with one short general safety tip. If a district is in the NOT IN GRID "
    "line, say the forecast grid has no square for it, give the country picture from BANDS and "
    "HIGH-RISK DISTRICTS, and advise the user to check local official notices. Never say "
    "'data does not match', 'not found' or 'no information'. Rules: never claim PM2.5 or other "
    "pollution levels, because the smoke layer is only a geometric wind cone; "
    "WHY RULE: for a risky place, always give the WHY from the WHY_RISK words in the data block "
    "(days with no rain, low rain in 30 days, low wetness, heat, dry ground, wind). Say the words "
    "plainly. CAUSE RULE: FIRMS satellites never tell the cause, so say: Not told by satellite. "
    "Cause is not guessed. Never invent a cause. If a BIPAD government alert gives a cause or "
    "description, use only those words. admit the model is a proof of concept on 2-3 seasons. Answer in "
    "The language set in LANGUAGE below, or the language of the question if none is set. Keep the answer under "
    "80 words and give numbers when the data has them."
)


LANGUAGE_NAMES = {
    "en": "English",
    "ne": "Nepali (नेपाली, Devanagari script)",
    "mai": "Maithili (मैथिली, Devanagari script)",
}

def language_instruction(language) -> str:
    """Tell the model which language to answer in. Empty means: follow the question."""
    code = str(language or "").strip().lower()
    name = LANGUAGE_NAMES.get(code)
    if not name:
        return ""
    return (
        f"\nLANGUAGE: Answer entirely in {name}. Use simple, short sentences that are easy "
        "to hear aloud. Do not add English translations unless a number or name needs it."
    )

class ChatConfigError(RuntimeError):
    """The Gemini API key is missing."""


class ChatError(RuntimeError):
    """Gemini answered with an error."""


def api_key() -> str:
    """Read the key from the environment or from a local ``.env`` file."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()

    env_path = ENV_PATH
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    return ""


def save_api_key(key: str, path=None) -> Path:
    """Write the key to the local ``.env`` file, so it stays on this machine."""
    key = (key or "").strip()
    env_path = Path(path) if path else ENV_PATH
    lines = []
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            name = line.split("=", 1)[0].strip()
            if name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                continue
            if line.strip():
                lines.append(line)
    lines.append(f"GEMINI_API_KEY={key}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def key_hint() -> str:
    """Last four characters of the key, for the status line."""
    key = api_key()
    return f"…{key[-4:]}" if len(key) >= 4 else ""


def is_configured() -> bool:
    return bool(api_key())


def model_name() -> str:
    return (os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _fmt(value, digits=2):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "?"


_COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _compass(degrees) -> str:
    return _COMPASS[int((float(degrees or 0) + 22.5) // 45) % 8]


def _district_block(cells, plumes, fires):
    """One plain line per district, so low-risk districts still get an answer.

    Each fire point is assigned to its nearest grid square, which gives
    a fires-today count per district. Smoke notes come from the plumes.
    """
    by_district = {}
    for cell in cells:
        by_district.setdefault(cell.get("district"), []).append(cell)

    fire_count = {}
    for fire in fires or []:
        try:
            flat, flon = float(fire["lat"]), float(fire["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        best, best_dist = None, None
        for cell in cells:
            try:
                dist = (float(cell["lat"]) - flat) ** 2 + (float(cell["lon"]) - flon) ** 2
            except (KeyError, TypeError, ValueError):
                continue
            if best_dist is None or dist < best_dist:
                best, best_dist = cell, dist
        if best and best.get("district"):
            name = best["district"]
            fire_count[name] = fire_count.get(name, 0) + 1

    smoke_note = {}
    for plume in plumes or []:
        smoke_note[plume.get("district")] = (
            f"smoke plume from here toward {plume.get('target_city')}"
        )
        smoke_note[plume.get("target_city")] = (
            f"smoke coming from {plume.get('district')}"
        )

    lines = []
    for name in sorted(d for d in by_district if d):
        worst = max(by_district[name], key=lambda c: float(c.get("risk_score") or 0.0))
        features = worst.get("features") or {}
        lines.append(
            "{name} {score} {band}; wind {wind} km/h from {comp}; rain30d {rain} mm; "
            "dry {dsr} d; fires today {fires}; {smoke}".format(
                name=name,
                score=_fmt(worst.get("risk_score")),
                band=worst.get("risk_band"),
                wind=worst.get("wind_speed"),
                comp=_compass(worst.get("wind_dir")),
                rain=features.get("rain_30d", "?"),
                dsr=features.get("days_since_rain", "?"),
                fires=fire_count.get(name, 0),
                smoke=smoke_note.get(name, "no smoke drift flagged"),
            )
        )

    try:
        from .alerts import DISTRICT_NP
    except Exception:
        try:
            from alerts import DISTRICT_NP
        except Exception:
            DISTRICT_NP = {}
    missing = sorted(set(DISTRICT_NP) - set(by_district))
    return lines, missing


def build_context(day, plumes, alert, metrics, fires, selected=None) -> str:
    """Turn one forecast day into a compact text block for the model."""
    cells = day.get("cells", [])
    bands = {"high": 0, "medium": 0, "low": 0}
    for cell in cells:
        band = cell.get("risk_band")
        if band in bands:
            bands[band] += 1

    ranked = sorted(cells, key=lambda c: -float(c.get("risk_score") or 0.0))
    high = [c for c in ranked if c.get("risk_band") == "high"]

    lines = [
        f"FORECAST DAY: +{day.get('day_offset', 0)} ({day.get('date')}) of 3",
        f"GRID: {len(cells)} squares of 0.5 degrees over Nepal",
        f"BANDS: high {bands['high']} / medium {bands['medium']} / low {bands['low']}",
        "HIGH-RISK DISTRICTS (worst first): "
        + (", ".join(f"{c.get('district')} {_fmt(c.get('risk_score'))}" for c in high[:8]) or "none"),
        "TOP SQUARES (district, score, band, wind, key reasons):",
    ]
    for cell in ranked[:6]:
        features = cell.get("features") or {}
        reasons = "; ".join(cell.get("top_reasons") or []) or "none"
        lines.append(
            "  - {district} {score} {band}; wind {wind} km/h from {wdir} deg; "
            "tmax {tmax} C, rh {rh}%, rain30d {rain} mm, dry {dsr} d; {reasons}".format(
                district=cell.get("district"),
                score=_fmt(cell.get("risk_score")),
                band=cell.get("risk_band"),
                wind=cell.get("wind_speed"),
                wdir=round(float(cell.get("wind_dir") or 0)),
                tmax=features.get("tmax", "?"),
                rh=features.get("rh_min", "?"),
                rain=features.get("rain_30d", "?"),
                dsr=features.get("days_since_rain", "?"),
                reasons=reasons,
            )
        )

    if plumes:
        lines.append("SMOKE PLUMES (rule: 45 degree cone, 300 km range):")
        for plume in plumes[:5]:
            lines.append(
                "  - from {district} toward {city}: {dist} km, drift {drift} deg, ETA {eta} h".format(
                    district=plume.get("district"),
                    city=plume.get("target_city"),
                    dist=round(float(plume.get("distance_km") or 0)),
                    drift=round(float(plume.get("drift_dir") or 0)),
                    eta=plume.get("eta_hours"),
                )
            )
    else:
        lines.append("SMOKE PLUMES: none flagged for this day.")

    if alert:
        lines.append(f"NEPALI SMS ({alert.get('char_count')} chars): {alert.get('sms')}")
        lines.append(f"SMS IN ENGLISH: {alert.get('sms_en')}")

    if fires is not None:
        lines.append(f"ACTIVE FIRES TODAY (NASA FIRMS): {len(fires)} detections")

    if selected:
        features = selected.get("features") or {}
        lines.append(
            "SELECTED SQUARE: {district} {cell_id} score {score} {band}; wind {wind} km/h from {wdir} deg; "
            "tmax {tmax} C, rh_min {rh}%, rain_7d {r7} mm, rain_14d {r14} mm, rain_30d {r30} mm, "
            "days_since_rain {dsr}, soil_moist {soil}, elevation {elev} m; reasons: {reasons}".format(
                district=selected.get("district"),
                cell_id=selected.get("cell_id"),
                score=_fmt(selected.get("risk_score")),
                band=selected.get("risk_band"),
                wind=selected.get("wind_speed"),
                wdir=round(float(selected.get("wind_dir") or 0)),
                tmax=features.get("tmax", "?"),
                rh=features.get("rh_min", "?"),
                r7=features.get("rain_7d", "?"),
                r14=features.get("rain_14d", "?"),
                r30=features.get("rain_30d", "?"),
                dsr=features.get("days_since_rain", "?"),
                soil=features.get("soil_moist", "?"),
                elev=features.get("elevation", "?"),
                reasons="; ".join(selected.get("top_reasons") or []) or "none",
            )
        )

    district_lines, not_in_grid = _district_block(cells, plumes, fires)
    lines.append(
        "DISTRICTS (every district: worst square score, band, wind, rain, fires today, smoke):"
    )
    lines.extend("  - " + line for line in district_lines)
    if not_in_grid:
        lines.append(
            "DISTRICTS NOT IN GRID (the forecast grid has no square for these): "
            + ", ".join(not_in_grid)
        )

    if metrics:
        model = metrics.get("model_metrics") or {}
        base = metrics.get("baseline_metrics") or {}
        lines.append(
            "MODEL: {name}; ROC-AUC {auc} (baseline {bauc}), top-10% hit rate {hit} (baseline {bhit}), "
            "precision {prec} (baseline {bprec}), recall {rec} (baseline {brec}); trained {train}, tested {test}.".format(
                name=metrics.get("model_name", "random forest"),
                auc=_fmt(model.get("roc_auc")),
                bauc=_fmt(base.get("roc_auc")),
                hit=_fmt(model.get("top_10_pct_hit_rate"), 3),
                bhit=_fmt(base.get("top_10_pct_hit_rate"), 3),
                prec=_fmt(model.get("precision")),
                bprec=_fmt(base.get("precision")),
                rec=_fmt(model.get("recall")),
                brec=_fmt(base.get("recall")),
                train="+".join(metrics.get("train_seasons") or []),
                test=metrics.get("test_season", "?"),
            )
        )

    lines.append(
        "LIMITS: smoke is a geometric wind cone, not a pollution model; ignition is not modelled; "
        "satellites miss fires under cloud; data is a proof of concept."
    )
    return "\n".join(lines)


import json as _json


def _check(status, response):
    if status == 404:
        raise LookupError(model_name())
    if status in (401, 403):
        raise ChatError("Gemini rejected the API key. Make a new key in Google AI Studio.")
    if status == 429:
        raise ChatError("Gemini rate limit reached. Wait a moment and try again.")
    if status >= 400:
        detail = ""
        try:
            detail = (response.json().get("error") or {}).get("message", "")[:160]
        except ValueError:
            pass
        raise ChatError(f"Gemini error {status}. {detail}".strip())


def stream_ask(question: str, context: str, history=None, language=None):
    """Yield answer chunks as Gemini writes them. Yields str chunks."""
    key = api_key()
    if not key:
        raise ChatConfigError("GEMINI_API_KEY is not set")

    question = question.strip()[:MAX_QUESTION_CHARS]
    contents = []
    for turn in (history or [])[-MAX_HISTORY:]:
        role = "user" if str(turn.get("role")) == "user" else "model"
        text = str(turn.get("text") or "")[:1000]
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": f"DATA\n{context}\n\nQUESTION\n{question}"}]})

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION + language_instruction(language)}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 300},
    }
    url = f"{API_ROOT}/{model_name()}:streamGenerateContent?alt=sse"
    try:
        response = requests.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=TIMEOUT_S,
            stream=True,
        )
    except requests.RequestException as error:
        raise ChatError(f"Gemini did not answer: {error.__class__.__name__}") from error

    _check(response.status_code, response)
    yielded = False
    for line in response.iter_lines():
        if not line or not line.startswith(b"data:"):
            continue
        try:
            chunk = _json.loads(line[5:])
            parts = chunk["candidates"][0]["content"]["parts"]
        except (ValueError, KeyError, IndexError):
            continue
        text = "".join(p.get("text", "") for p in parts)
        if text:
            yielded = True
            yield text
    if not yielded:
        raise ChatError("Gemini returned an empty answer. Try again.")


def _post(model: str, key: str, payload: dict) -> str:
    url = f"{API_ROOT}/{model}:generateContent"
    try:
        response = requests.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as error:
        raise ChatError(f"Gemini did not answer: {error.__class__.__name__}") from error

    _check(response.status_code, response)

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
    except (ValueError, KeyError, IndexError) as error:
        raise ChatError("Gemini returned an empty answer.") from error

    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ChatError("Gemini returned an empty answer.")
    return text


def ask(question: str, context: str, history=None, language=None) -> tuple[str, str]:
    """Ask Gemini about the data. Returns the answer and the model name."""
    key = api_key()
    if not key:
        raise ChatConfigError("GEMINI_API_KEY is not set")

    question = question.strip()[:MAX_QUESTION_CHARS]
    contents = []
    for turn in (history or [])[-MAX_HISTORY:]:
        role = "user" if str(turn.get("role")) == "user" else "model"
        text = str(turn.get("text") or "")[:2000]
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": f"DATA\n{context}\n\nQUESTION\n{question}"}]})

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION + language_instruction(language)}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 300},
    }

    model = model_name()
    try:
        return _post(model, key, payload), model
    except LookupError:
        raise ChatError(f"Model {model} is not available for this key.") from None
