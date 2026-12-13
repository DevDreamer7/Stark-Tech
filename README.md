# 🔥 Nepal Fire & Smoke Watch

**An AI-powered forest-fire risk forecast and smoke-drift early-warning dashboard for Nepal, with ready-to-send Nepali SMS alerts.**

[Status](https://img.shields.io/badge/status-proof%20of%20concept-orange) [Python](https://img.shields.io/badge/python-3-blue) [Flask](https://img.shields.io/badge/backend-Flask-lightgrey) [scikit-learn](https://img.shields.io/badge/ML-scikit--learn-f89939) [Runs on 8 GB RAM](https://img.shields.io/badge/runs%20on-8%20GB%20RAM-green)

<!-- TODO: add a screenshot or GIF of the dashboard, e.g. docs/dashboard.png -->

<!-- ![Dashboard screenshot](docs/dashboard.png) -->

---

## Contents

- [At a glance](#at-a-glance)
- [Project status (read this first)](#project-status-read-this-first)
- [Why this exists](#why-this-exists)
- [How this differs from existing tools](#how-this-differs-from-existing-tools)
- [Features](#features)
- [How it works](#how-it-works)
- [Quickstart](#quickstart-dashboard-with-cached-data)
- [Using the dashboard](#using-the-dashboard)
- [Refreshing data & retraining](#refreshing-data--retraining-live-pipeline)
- [Configuration](#configuration)
- [API endpoints](#api-endpoints)
- [Data files](#data-files-shared-contracts)
- [Model & evaluation](#model--evaluation)
- [Alerts: what is and isn't sent](#alerts-what-is-and-isnt-sent)
- [Repository structure](#repository-structure)
- [Tech stack](#tech-stack)
- [Tests](#tests)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)
- [Data sources & credits](#data-sources--credits)
- [Team & license](#team--license)

---

## At a glance

|||
|---|---|
|**Problem**|Pre-monsoon forest fires (January–May) in Nepal's mid-hills push hazardous smoke into Kathmandu Valley and Terai cities, and people often notice only when the smoke arrives.|
|**What we built**|A 3-day fire-risk forecast, a simple wind-based smoke-drift check, and a Nepali SMS alert, all on one interactive map.|
|**AI component**|A `RandomForestClassifier` trained on past NASA FIRMS fire detections and weather, evaluated with a strict time split against a simple baseline.|
|**Who it's for**|Health and forestry officials, local governments, NGOs, and the public in Nepal.|
|**Runs on**|A basic laptop (8 GB RAM, no GPU). Cached data lets the dashboard run fully offline.|

> **Honest framing:** the model predicts where _conditions favour_ fire, not who lights it. Most fires in Nepal are human-ignited. See [Limitations](#limitations).

---

## Project status (read this first)

> ⚠️ **The committed `data/*.json` files and the metrics below were produced in offline `--fallback` mode, using cached synthetic data, not live NASA FIRMS and Open-Meteo data.** They exist so the dashboard works out of the box and so the code path can be tested. **The reported ROC-AUC and hit rates are not evidence that the model works on real Nepali fire data.** To get real results, run the [live pipeline](#refreshing-data--retraining-live-pipeline) with a FIRMS key and report the new `data/metrics.json`.

What is done: full data → features → train → forecast → API → dashboard pipeline, smoke-drift engine, Nepali SMS composer, grounded chat assistant, 34 unit tests. What is not done yet: validation on live historical data, comparison against existing national tools, real SMS delivery. See [Roadmap](#roadmap).

---

## Why this exists

Nepal's fire season degrades air quality across the country. Fires, weather and air quality are usually viewed in separate places, and warnings tend to be written for specialists. This project explores a **public-facing, Nepali-language layer** that connects three questions in one view:

1. **Where** are conditions most favourable for fire over the next three days?
2. **Which** cities could the smoke reach, and roughly when?
3. **What** should people be told, in plain Nepali, in under 160 characters?

---

## How this differs from existing tools

Existing national and regional systems already do important work. This project is designed to **complement** them, not replace them.

|Existing tool|What it provides|
|---|---|
|**ICIMOD / DoFSC Forest Fire Detection and Monitoring System**|MODIS/VIIRS fire detections (historical and near-real-time), damage reporting, email subscription, and a two-day fire outlook built from weather variables.|
|**ICIMOD Air Quality Watch – HKH**|Regional air-quality portal with PM₂.₅ forecasts from the WRF-Chem physical model.|
|**IQAir, Safa Hawa and similar apps**|Live air-quality readings from sensors, with hourly and daily AQI forecasts.|

**What Nepal Fire & Smoke Watch adds:**

|Difference|Detail|
|---|---|
|**Learned fire-risk model**|Trained on past fire detections and weather, with a transparent baseline comparison and feature importances, instead of a weather index alone.|
|**Fire-to-city link**|Connects "these districts are high risk" to "smoke may reach Kathmandu/Birgunj/..." in one map and one message.|
|**Public-facing Nepali alerts**|Plain-language Nepali Unicode SMS preview (with English translation), designed for non-specialists.|
|**Explainable and grounded**|Each cell shows why it was flagged; the chat assistant answers only from the app's own data.|
|**Lightweight and open**|Uses free data sources and runs on modest hardware, so it is easy to copy and adapt.|

**What it does _not_ do better:** the smoke layer is a simple geometric wind rule. It is **not** a substitute for a physical dispersion model such as WRF-Chem and does not predict PM₂.₅.

---

## Features

- **ML fire-risk forecast:** `RandomForestClassifier` (`class_weight="balanced"`) on a 0.5° grid predicts, for each cell and each of the next 3 days, how favourable weather and fuel conditions are for a fire.
- **Rule-based smoke drift:** for high-risk cells, forecast wind is projected to check whether smoke is aimed at Kathmandu or a major Terai city, with distance and estimated arrival time (ETA).
- **Interactive dashboard:** Leaflet map with risk heatmap, today's active-fire dots, wind arrows, smoke plumes, a `[Today | +1 | +2]` day slider, district drill-down, and model evaluation metrics.
- **Nepali SMS preview:** Unicode Nepali alert (target ≤160 characters) with English translation. **Preview only; nothing is sent** (see [Alerts](#alerts-what-is-and-isnt-sent)).
- **Gemini chat assistant (optional):** ask questions about the current forecast in English, Nepali, Hindi, Maithili or Urdu, with a **Listen** button that reads answers aloud (`edge-tts` neural voices, browser-voice fallback). Answers are grounded only in the app's own data.
- **Works offline:** committed cached data lets the dashboard run without any API keys.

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
2. **Learn once, predict daily.** Training uses a strict _time split_ (train on 2023–2024, test on 2025, never shuffled) and is compared against a simple `days_since_rain > 10` baseline. Daily prediction builds the same cards from the 3-day forecast (including 30 past days so dry-spell features are correct for future days) and asks the model for a probability.
3. **Smoke is rules, not ML.** Weather reports the direction wind comes **FROM**, so smoke drifts **TO** `(wind_dir + 180) % 360`. A plume is flagged when that drift bearing is within a 45° cone of the bearing to a target city (Kathmandu, Birgunj, Biratnagar, Nepalgunj, Butwal) and the city is within 300 km. ETA ≈ distance ÷ wind speed.
4. **Percentile risk bands.** Scores are banded per day: top 10% = `high`, next 20% = `medium`, bottom 70% = `low`. This keeps the map actionable even when raw probabilities are small.
5. **Chat stays grounded.** `src/chat.py` builds a data block from the selected forecast day (per-district worst scores, wind, rain, fires, smoke notes), the alert, and metrics, and instructs Gemini to answer only from that block, never inventing PM₂.₅ levels or fire causes. District names in the SMS and chat are translated for all districts in the grid.

---

## Quickstart (dashboard with cached data)

The committed `data/*.json` files let the dashboard run offline, out of the box. No API keys are needed.

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the unit tests (34 tests)
.venv/bin/python -m unittest discover -s tests -v

# Start the Flask dashboard
.venv/bin/python app.py
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> Only Flask is needed to serve the core dashboard from cached data. The chat needs `requests` (plus a Gemini key, see [Configuration](#configuration)); speech needs `edge-tts`; the data/ML pipeline additionally needs `pandas`, `numpy`, `scikit-learn` and `joblib`. All are listed in `requirements.txt`.

---

## Using the dashboard

1. **Pick a day** with the `[Today | +1 | +2]` slider. The heatmap, wind arrows and smoke plumes update together.
2. **Read the map:** colour shows risk band (low / medium / high); dots are today's satellite-detected fires; arrows show forecast wind; translucent plumes show where smoke may drift.
3. **Click a cell or district** to see its risk score, weather inputs and the top reasons the model flagged it.
4. **Check the SMS preview** to see the Nepali alert that would be sent for that day, with its English translation and character count.
5. **Open the metrics panel** to see how the model compared with the baseline on the held-out season.
6. **Ask the assistant** (optional, needs a Gemini key) things like "Which districts are highest risk tomorrow?" or "Will smoke reach Kathmandu?" It answers only from the data on screen.

---

## Refreshing data & retraining (live pipeline)

1. Request a free `MAP_KEY` from [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/area/) and export it:
    
    ```bash
    export FIRMS_MAP_KEY="YOUR_KEY_HERE"
    ```
    
    (Windows PowerShell: `$env:FIRMS_MAP_KEY="YOUR_KEY_HERE"`)
    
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
    - **Offline mode:** add `--fallback` to `fetch_data.py` and `predict_forecast.py` to generate or use cached synthetic data instead of live APIs. **The currently committed JSON files were produced this way** (see [Project status](#project-status-read-this-first)).
    - `scripts/make_mock_data.py` writes mock `forecast_risk.json`, `fires_today.json` and `metrics.json` so the frontend can run before real ML outputs exist.
    - The trained model (`models/fire_rf.joblib`) is generated locally by `train_eval.py` and is not committed.

**Low-spec tip:** the 0.5° grid keeps everything small (tens of thousands of rows), so the pipeline runs comfortably on 8 GB RAM. If your machine is slow, run the fetch and training steps in Google Colab and copy only the resulting `data/*.json` and model file back.

---

## Configuration

|Variable / setting|Where|Notes|
|---|---|---|
|`FIRMS_MAP_KEY`|env var|Required for live NASA FIRMS fetches (`src/fetch_data.py`, `src/predict_forecast.py`). Never commit a real key.|
|`GEMINI_API_KEY` (or `GOOGLE_API_KEY`)|env var or local `.env`|Optional. Enables the chat assistant. Copy `.env.example` to `.env` and fill it in, or paste the key in the dashboard key box (saved only to your local `.env`, which is gitignored). Get a free key at https://aistudio.google.com/apikey. Without a key the dashboard works normally and chat shows a setup hint (`503`).|
|`GEMINI_MODEL`|env var / `.env`|Optional chat model override (default set in `src/chat.py`; check it is a currently available model name).|
|Basemap|`static/index.html`|Esri World Dark Gray tiles (no key required).|

> 🔒 **Security note:** `POST /api/chat/key` writes a key into the server's local `.env`. That is convenient for a local demo, but **do not expose this endpoint on a public deployment.** Disable it, or set the key via environment variables only, before hosting the app online.

---

## API endpoints

Base URL: `http://127.0.0.1:5000`. Invalid `day` values return `400`; a missing data file returns `503`.

|Endpoint|Description|
|---|---|
|`GET /api/risk?day=0..2`|Grid cells for one forecast day: `risk_score` (0–1), `risk_band` (`low`/`medium`/`high`), `district`, wind, features, and `top_reasons`|
|`GET /api/fires`|Today's FIRMS active-fire detections (`lat`, `lon`, `brightness`, `confidence`, acquisition date/time)|
|`GET /api/wind?day=0..2`|Per-cell `wind_speed`, `wind_dir` (meteorological **FROM**, degrees) and `drift_dir` (**TO** = FROM + 180°)|
|`GET /api/smoke?day=0..2`|Smoke plumes from high-risk cells aimed at target cities: bearing difference, distance (km), ETA (hours), cone/range parameters|
|`GET /api/alert?day=0..2`|Composed Nepali Unicode SMS (target ≤160 chars, hard limit 200) + English translation, districts/cities flagged, char count|
|`GET /api/metrics`|Time-split evaluation vs. baseline and feature importances (see below)|
|`GET /api/chat`|Chat status: `configured`, `model`, masked key hint|
|`POST /api/chat`|Ask the Gemini assistant. Body: `{message, day, cell_id?, history?, language?, stream?}` → `{reply, model, day, date}` (streaming text when `stream: true`). `400` on empty message/invalid day, `503` when no Gemini key is configured, `502` on upstream error|
|`POST /api/chat/key`|Save a Gemini key pasted in the dashboard into the local `.env` (never committed). Body: `{key}`. **Local use only; see security note above.**|
|`POST /api/speech`|Text-to-speech MP3 for a chat answer. Body: `{text, language?}` → `audio/mpeg`; `502` with `fallback: true` when the voice service is unreachable (browser voice is used instead)|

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

Quick check from a terminal:

```bash
curl "http://127.0.0.1:5000/api/alert?day=0"
```

---

## Data files (shared contracts)

The Flask app reads these JSON files from `data/` (cached by file mtime, so regenerating them is picked up without a restart):

|File|Contents|
|---|---|
|`data/forecast_risk.json`|`generated_at` + `days[]` (offsets 0, 1, 2). Each cell: `cell_id`, `lat`, `lon`, `district`, `risk_score`, `risk_band`, `wind_speed`, `wind_dir`, `features{…}`, `top_reasons[]`. Current cached snapshot: 61 cells/day.|
|`data/fires_today.json`|`date`, `source`, `fires[]` (currently the cached-fallback source, 25 points).|
|`data/metrics.json`|Train/test seasons, model vs. baseline metrics, feature importances.|

Pipeline inputs/outputs under `data/` (not required by the dashboard): `grid_nepal.csv`, `weather_history.csv`, `firms_history.csv`, `training_cards.csv`.

---

## Model & evaluation

`RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced")`, trained 2023–2024, tested on the unseen 2025 season.

**Features (13):** `tmax`, `rh_min`, `precip`, `wind_speed`, `wind_dir`, `soil_moist`, `elevation`, `rain_7d`, `rain_14d`, `rain_30d`, `days_since_rain`, `tmax_3d`, `month`.

Current `data/metrics.json`:

|Metric|Model|Baseline (`days_since_rain > 10`)|
|---|---|---|
|ROC-AUC|**0.8324**|0.5305|
|Precision (top-10% threshold)|0.0141|0.0034|
|Recall|0.4062|0.3125|
|Top-10% hit rate|**0.0141**|0.0033|
|Base fire rate|0.0035|n/a|

> ⚠️ These numbers come from the **synthetic fallback data** (see [Project status](#project-status-read-this-first)). Replace them with results from the live pipeline before citing them.

**Reading the numbers:**

- **Lift over chance:** fires are rare (0.35% of cell-days), so absolute precision is low. The model's top-10% riskiest cells burn at about **4× the base rate** (0.0141 ÷ 0.0035), while the baseline's top cells are roughly at chance (≈0.95×).
- **Why not accuracy?** With ~99.7% negative cards, always predicting "no fire" would look deceptively accurate, so accuracy is deliberately not reported.
- **What the model learned:** top importances are `rh_min` (0.25), `tmax` (0.14), `tmax_3d` (0.11), `elevation` (0.09) and `soil_moist` (0.08), meaning sustained dryness and heat drive risk, which is consistent with fire science.
- **Time split, no shuffling:** training on earlier seasons and testing on the latest avoids leaking future information.

---

## Alerts: what is and isn't sent

- **The SMS is a preview.** The app composes the Nepali alert text but **does not send messages to anyone.**
- **Real-world deployment would need:** a licensed SMS gateway with a registered sender ID, a subscriber list where people **opted in** by district, partnership with the authorities who own alert thresholds and wording (e.g. forestry, health and environment agencies), and a **human review step** before any alert goes out.
- **Why the caution:** a false alarm erodes trust, and this model is a proof of concept with limited training data. Do not use it to issue real public warnings.
- **Other delivery ideas to explore:** a Telegram bot for opt-in demo alerts, community and FM radio for low-connectivity areas, and a dashboard for officials.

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

Python 3 · Flask · scikit-learn (RandomForest) · pandas / numpy · NASA FIRMS · Open-Meteo · Gemini API (optional chat) · edge-tts (optional speech) · Leaflet (Esri dark basemap) · vanilla JS frontend

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v   # 34 tests (after pip install -r requirements.txt)
# or, if pytest is installed:
.venv/bin/pytest tests/ -v
```

- `test_smoke.py` (17 tests) covers the wind FROM→TO convention, plume flagging range/cone limits, ETA math, haversine/bearing helpers, and Nepali SMS generation and length caps.
- `test_chat.py` (17 tests) covers the grounded chat context builder, district/language handling, voice selection, and API-key save/read logic (no live Gemini or TTS calls).

> The tests cover the smoke, SMS and chat logic. They do **not** validate the ML model's real-world accuracy.

---

## Limitations

- **Weather conditions, not ignition:** most forest fires in Nepal are human-ignited; the model maps where weather and fuel conditions favour fire, not who lights it.
- **Satellite label gaps:** NASA FIRMS can miss fires under heavy cloud cover or between satellite overpasses, so training labels are imperfect.
- **Simplified smoke layer:** geometric wind-cone drift only, with no terrain channelling, mixing height, or PM₂.₅/AQI prediction. Output is phrased as "smoke may reach …", not an air-quality forecast.
- **Simplified geography:** a hand-drawn Nepal polygon, 0.5° cells, and nearest-centroid district assignment (not true district-boundary joins).
- **Proof of concept:** 2–3 seasons of data, and the committed outputs come from `--fallback` data. This complements, and does not replace, operational systems such as Nepal's national fire monitoring services and regional air-quality forecasts.
- **Chat grounding:** the assistant only sees numbers the app supplies, but it is still a language model. Treat answers as an explainability aid over the same data shown on the map, not as an official warning source. It is instructed never to claim PM₂.₅ levels or fire causes.
- **Not an official warning system:** do not rely on this app for safety decisions. Follow guidance from official agencies.

---

## Roadmap

Ideas for taking this beyond a proof of concept (not yet implemented):

- [ ] Run the live pipeline and publish real held-out metrics
- [ ] Compare the risk model against the national two-day fire outlook, where its history is available
- [ ] Add more fire seasons and report year-by-year performance
- [ ] Calibrate probabilities (e.g. reliability curves) so scores can be read as likelihoods
- [ ] Replace nearest-centroid districts with true district/municipality boundaries (GeoJSON)
- [ ] Validate the smoke-drift flags against observed PM₂.₅ (e.g. OpenAQ stations in Kathmandu) and consider combining with regional air-quality forecasts
- [ ] Opt-in Telegram bot for demo alerts, with a human-review step
- [ ] Add a Nepali-first interface toggle across the whole dashboard
- [ ] Engage forestry, health and clean-air stakeholders for feedback on thresholds and wording

---

## Troubleshooting

|Problem|Likely fix|
|---|---|
|Dashboard shows no data or `/api/*` returns `503`|A file in `data/` is missing. Run `scripts/make_mock_data.py` or the pipeline.|
|Chat says it needs setup (`503`)|No Gemini key found. Add `GEMINI_API_KEY` to `.env` or paste it in the dashboard key box.|
|Chat returns `502`|Upstream Gemini error. Check the key, quota, and that `GEMINI_MODEL` is a valid, available model name.|
|"Listen" falls back to a robotic voice|The `edge-tts` service was unreachable (needs internet); the browser voice is used instead.|
|`fetch_data.py` fails or returns nothing|Check `FIRMS_MAP_KEY` is set and valid, or use `--firms-csv PATH` / `--fallback`.|
|Out-of-memory on a small PC|Keep the 0.5° grid, limit years, close other apps, or run fetch/train in Google Colab.|
|Nepali text shows as boxes|Your browser or terminal lacks a Devanagari font; the dashboard itself uses Unicode and should render in modern browsers.|

---

## Data sources & credits

- **Fire detections:** [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) (MODIS/VIIRS active fire data). We acknowledge the use of data from NASA's Fire Information for Resource Management System (FIRMS).
- **Weather:** [Open-Meteo](https://open-meteo.com/) (historical and forecast data; please follow their attribution and usage terms).
- **Basemap:** Esri World Dark Gray tiles.
- **Chat and speech (optional):** Google Gemini API; Microsoft Edge neural voices via `edge-tts`.
- **Context and inspiration:** ICIMOD and Nepal's Department of Forests and Soil Conservation for national fire monitoring, and ICIMOD's Air Quality Watch – HKH for regional air-quality forecasting. This project is an independent hackathon prototype and is **not affiliated with or endorsed by** these organisations.

---

## Team & license

<!-- TODO: fill in -->

- **Team:** _names and roles_
- **Built for:** _hackathon name, date_
- **License:** _choose one (e.g. MIT) and add a LICENSE file_
- **Contact / feedback:** _email or GitHub issues link_
