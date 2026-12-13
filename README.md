# Nepal Fire & Smoke Watch

An AI-powered forest fire risk forecasting and smoke-drift early-warning dashboard for Nepal.

Nepal's mid-hills suffer severe pre-monsoon forest fires (January–May) that push hazardous smoke into Kathmandu Valley and Terai cities. Existing portals show where fires are *already burning* — this app adds a forward-looking layer: a 3-day ML fire-risk forecast, a simple wind-based smoke-drift check, and a ready-to-send Nepali SMS alert.

- **ML fire-risk forecast** — a `RandomForestClassifier` (`class_weight="balanced"`) trained on a 0.5° grid over Nepal predicts, for every grid cell and each of the next 3 days, how favourable weather/fuel conditions are for a fire.
- **Rule-based smoke drift** — for high-risk cells, forecast wind is projected to see whether smoke is aimed at Kathmandu or a major Terai city, with distance and estimated arrival time (ETA).
- **Dashboard + Nepali SMS** — Flask API + interactive Leaflet map with risk heatmap, today's active-fire dots, wind arrows, smoke plumes, a `[Today | +1 | +2]` day slider, click-for-details district drill-down, a Nepali Unicode SMS preview (with English translation), and model evaluation metrics.
- **Gemini chat assistant (optional)** — ask questions about the current forecast in the dashboard. Answers are grounded *only* in the app's own data (risk cells, plumes, alert, metrics, today's fires) and can be given in English, Nepali, Hindi, Maithili, or Urdu, with a **Listen** button that reads answers aloud using server neural voices (`edge-tts`, browser-voice fallback).

> **Honest framing:** the model predicts where *conditions favour* fire, not who lights it. Most fires in Nepal are human-ignited. See [Limitations](#limitations).

---

## How it works

```text
NASA FIRMS (fire labels) ──┐
Open-Meteo (weather) ──────┼─► situation cards (cell × day + features + label)
Nepal 0.5° grid ───────────┘            │
                                        ▼
                          train RandomForest (time split, vs. baseline)
                                        │
                                        ▼
Open-Meteo 3-day forecast ──► risk score per cell ──► heatmap (low / medium / high)
                                        │
                                        ▼  (high-risk cells only)
                          wind drift = (wind_dir + 180) % 360
                          flag if within 45° cone & 300 km of a target city → ETA
                                        │
                                        ▼
                     Nepali SMS alert + Leaflet dashboard (Flask API)
```

Key ideas:

1. **Situation cards.** One card = one grid square on one day: weather facts (max temp, min humidity, rain, wind, soil moisture, elevation, month) plus dry-spell features computed from history (`rain_7d`, `rain_14d`, `rain_30d`, `days_since_rain`, `tmax_3d`). For past fire seasons, each card also carries the answer key: `1` if NASA FIRMS detected a fire in that cell that day, else `0`.
2. **Learn once, predict daily.** Training uses a strict *time split* (train on 2023–2024, test on 2025 — never shuffled) and is compared against a simple `days_since_rain > 10` baseline. Daily prediction builds the same cards from the 3-day forecast (including 30 past days so dry-spell features are correct for future days) and asks the model for a probability.
3. **Smoke is rules, not ML.** Weather reports the direction wind comes **FROM**, so smoke drifts **TO** `(wind_dir + 180) % 360`. A plume is flagged when that drift bearing is within a 45° cone of the bearing to a target city (Kathmandu, Birgunj, Biratnagar, Nepalgunj, Butwal) and the city is within 300 km. ETA ≈ distance ÷ wind speed.
4. **Percentile risk bands.** Scores are banded per day: top 10% = `high`, next 20% = `medium`, bottom 70% = `low`. This stays actionable even when raw probabilities are small.
5. **Chat stays grounded.** `src/chat.py` builds a data block from the selected forecast day (per-district worst scores, wind, rain, fires, smoke notes), the alert, and metrics, and instructs Gemini to answer only from that block — never inventing PM₂.₅ levels or fire causes. District names in the SMS/chat are translated for all districts in the grid.

---

## Quickstart (dashboard with cached data)

The committed `data/*.json` files let the dashboard run offline, out of the box:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Smoke-drift, SMS & chat unit tests (34 tests; see Tests section)
.venv/bin/python -m unittest discover -s tests -v

# Start the Flask dashboard
.venv/bin/python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> Only Flask is needed to serve the core dashboard from cached data. The chat needs `requests` (plus a Gemini key, see Configuration); speech needs `edge-tts`; the data/ML pipeline additionally needs `pandas`, `numpy`, `scikit-learn`, and `joblib` (all listed in `requirements.txt`).

---

## Refreshing data & retraining (live pipeline)

1. Request a free `MAP_KEY` from [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/area/), and export it:
   ```bash
   export FIRMS_MAP_KEY="YOUR_KEY_HERE"
   ```
2. Run the pipeline in order:
   ```bash
   .venv/bin/python src/grid.py           # 0.5° Nepal grid -> data/grid_nepal.csv
   .venv/bin/python src/fetch_data.py --years 2023 2024 2025
   .venv/bin/python src/features.py       # dry-spell features + FIRMS labels -> data/training_cards.csv
   .venv/bin/python src/train_eval.py     # train + evaluate -> models/fire_rf.joblib, data/metrics.json
   .venv/bin/python src/predict_forecast.py  # 3-day forecast -> data/forecast_risk.json, data/fires_today.json
   ```
   - `fetch_data.py` caches Open-Meteo history (`data/weather_history.csv`) and FIRMS detections (`data/firms_history.csv`); it also accepts `--firms-csv PATH` for a local FIRMS export.
   - `predict_forecast.py` fetches `past_days=30` + `forecast_days=3` from Open-Meteo so rolling rain features are correct on future days.
   - **Offline mode:** add `--fallback` to `fetch_data.py` and `predict_forecast.py` to generate/use cached synthetic data instead of live APIs. The currently committed JSONs were produced this way — treat the metrics below as a proof of concept, not live-validated performance.
   - `scripts/make_mock_data.py` writes mock `forecast_risk.json` / `fires_today.json` / `metrics.json` so the frontend can run before real ML outputs exist.
   - The trained model (`models/fire_rf.joblib`) is generated locally by `train_eval.py` and is not committed.

### Configuration

| Variable / setting | Where | Notes |
|---|---|---|
| `FIRMS_MAP_KEY` | env var | Required for live NASA FIRMS fetches (`src/fetch_data.py`, `src/predict_forecast.py`). Never commit a real key. |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | env var or local `.env` | Optional — enables the chat assistant. Copy `.env.example` to `.env` and fill it in, or paste the key in the dashboard key box (saved only to your local `.env`, which is gitignored). Get a free key at https://aistudio.google.com/apikey. Without a key the dashboard works normally and chat shows a setup hint (`503`). |
| `GEMINI_MODEL` | env var / `.env` | Optional chat model override (default `gemini-3.5-flash-lite` in `src/chat.py`). |
| Basemap | `static/index.html` | Esri World Dark Gray tiles (no key required). |

---

## API endpoints

Base URL: `http://127.0.0.1:5000`. Invalid `day` values return `400`; a missing data file returns `503`.

| Endpoint | Description |
|---|---|
| `GET /api/risk?day=0..2` | Grid cells for one forecast day: `risk_score` (0–1), `risk_band` (`low`/`medium`/`high`), `district`, wind, features, and `top_reasons` |
| `GET /api/fires` | Today's FIRMS active-fire detections (`lat`, `lon`, `brightness`, `confidence`, acquisition date/time) |
| `GET /api/wind?day=0..2` | Per-cell `wind_speed`, `wind_dir` (meteorological **FROM**, degrees) and `drift_dir` (**TO** = FROM + 180°) |
| `GET /api/smoke?day=0..2` | Smoke plumes from high-risk cells aimed at target cities: bearing difference, distance (km), ETA (hours), cone/range parameters |
| `GET /api/alert?day=0..2` | Composed Nepali Unicode SMS (target ≤160 chars, hard limit 200) + English translation, districts/cities flagged, char count |
| `GET /api/metrics` | Time-split evaluation vs. baseline and feature importances (see below) |
| `GET /api/chat` | Chat status: `configured`, `model`, masked key hint |
| `POST /api/chat` | Ask the Gemini assistant. Body: `{message, day, cell_id?, history?, language?, stream?}` → `{reply, model, day, date}` (streaming text when `stream: true`). `400` on empty message/invalid day, `503` when no Gemini key is configured, `502` on upstream error |
| `POST /api/chat/key` | Save a Gemini key pasted in the dashboard into the local `.env` (never committed). Body: `{key}` |
| `POST /api/speech` | Text-to-speech MP3 for a chat answer. Body: `{text, language?}` → `audio/mpeg`; `502` with `fallback: true` when the voice service is unreachable (browser voice is used instead) |

Example alert shape (`GET /api/alert?day=0`):

```json
{
  "date": "2025-05-29",
  "day_offset": 0,
  "sms": "⚠️ उच्च जोखिम: …",
  "sms_en": "High risk: high fire risk today in …",
  "char_count": 149,
  "limit": 160,
  "districts": ["Bara", "…"],
  "cities": ["Birgunj", "Kathmandu"],
  "has_high_risk": true,
  "has_smoke": true
}
```

---

## Data files (shared contracts)

The Flask app reads these JSON files from `data/` (cached by file mtime, so regenerating them is picked up without a restart):

| File | Contents |
|---|---|
| `data/forecast_risk.json` | `generated_at` + `days[]` (offsets 0, 1, 2). Each cell: `cell_id`, `lat`, `lon`, `district`, `risk_score`, `risk_band`, `wind_speed`, `wind_dir`, `features{…}`, `top_reasons[]`. Current cached snapshot: 61 cells/day. |
| `data/fires_today.json` | `date`, `source`, `fires[]` (currently the cached-fallback source, 25 points). |
| `data/metrics.json` | Train/test seasons, model vs. baseline metrics, feature importances. |

Pipeline inputs/outputs under `data/` (not required by the dashboard): `grid_nepal.csv`, `weather_history.csv`, `firms_history.csv`, `training_cards.csv`.

---

## Model & evaluation

`RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced")`, trained 2023–2024, tested on the unseen 2025 season. Features (13): `tmax`, `rh_min`, `precip`, `wind_speed`, `wind_dir`, `soil_moist`, `elevation`, `rain_7d`, `rain_14d`, `rain_30d`, `days_since_rain`, `tmax_3d`, `month`.

Current `data/metrics.json`:

| Metric | Model | Baseline (`days_since_rain > 10`) |
|---|---|---|
| ROC-AUC | **0.8324** | 0.5305 |
| Precision (top-10% threshold) | 0.0141 | 0.0034 |
| Recall | 0.4062 | 0.3125 |
| Top-10% hit rate | **0.0141** | 0.0033 |
| Base fire rate | 0.0035 | — |

Fires are rare (0.35% of cell-days), so precision is low in absolute terms even when the riskiest 10% of cells burn at ~4× the base rate. Top feature importances: `rh_min` (0.25), `tmax` (0.14), `tmax_3d` (0.11), `elevation` (0.09), `soil_moist` (0.08) — i.e. the model mainly learned that sustained dryness and heat drive risk, consistent with fire science. Accuracy is deliberately *not* reported: with ~99.7% negative cards, always predicting "no fire" would look deceptively accurate.

---

## Repository structure

```text
app.py                  Flask API (/api/*) + serves the dashboard
static/index.html       Leaflet dashboard (heatmap, fires, wind, smoke, SMS preview, metrics)
src/
  grid.py               0.5° Nepal grid + nearest-district mapping
  fetch_data.py         Open-Meteo history + NASA FIRMS fetch (or --fallback synthetic data)
  features.py           Dry-spell features + FIRMS labels -> training_cards.csv
  train_eval.py         Time-split training/evaluation -> models/fire_rf.joblib, data/metrics.json
  predict_forecast.py   3-day forecast -> data/forecast_risk.json, data/fires_today.json
  smoke.py              Rule-based smoke-drift engine (Haversine, bearing, 45° cone, 300 km, ETA)
  alerts.py             Nepali SMS composer (+ English translation, length fitting, all district names in Nepali)
  chat.py               Grounded Gemini chat (context builder, streaming, language choice, .env key handling)
  speak.py              Server neural voices via edge-tts (en/ne/hi/mai/ur), browser-voice fallback in UI
scripts/make_mock_data.py  Mock contract data for frontend-only runs
tests/test_smoke.py     17 unit tests (wind convention, geography, SMS formatting)
tests/test_chat.py      17 unit tests (chat context, language/voice helpers, key handling)
.env.example            Template for GEMINI_API_KEY / GEMINI_MODEL (copy to .env; .env is gitignored)
data/                   JSON contracts consumed by app.py (see above)
PROJECT_CONTEXT.md      Architecture/contract notes for contributors & AI assistants
```

## Tech stack

Python 3 · Flask · scikit-learn (RandomForest) · pandas/numpy · NASA FIRMS · Open-Meteo · Gemini API (optional chat) · edge-tts (optional speech) · Leaflet (Esri dark basemap) · vanilla JS frontend

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v   # 34 tests (after pip install -r requirements.txt)
# or, if pytest is installed:
.venv/bin/pytest tests/ -v
```

`test_smoke.py` (17 tests) covers the wind FROM→TO convention, plume flagging range/cone limits, ETA math, haversine/bearing helpers, and Nepali SMS generation/length caps. `test_chat.py` (17 tests) covers the grounded chat context builder, district/language handling, voice selection, and API-key save/read logic (no live Gemini or TTS calls).

---

## Limitations

- **Weather conditions, not ignition:** most forest fires in Nepal are human-ignited; the model maps where weather/fuel conditions favour fire, not who lights it.
- **Satellite label gaps:** NASA FIRMS can miss fires under heavy cloud cover or between satellite overpasses, so training labels are imperfect.
- **Simplified smoke layer:** geometric wind-cone drift only — no terrain channeling, mixing height, or PM₂.₅/AQI prediction. Output is phrased as "smoke may reach …", not an air-quality forecast.
- **Simplified geography:** a hand-drawn Nepal polygon, 0.5° cells, and nearest-centroid district assignment (not true district-boundary joins).
- **Proof of concept:** 2–3 seasons of data and currently cached `--fallback` outputs; this complements — and does not replace — operational systems such as Nepal's fire monitoring services.
- **Chat grounding:** the assistant only sees numbers the app supplies, but it is still a language model — answers should be treated as a explainability aid over the same data shown on the map, not as an official warning source. It is instructed never to claim PM₂.₅ levels or fire causes.
