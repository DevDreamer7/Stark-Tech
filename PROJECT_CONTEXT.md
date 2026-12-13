# Project Context for AI Assistants — Nepal Fire & Smoke Watch

This document summarizes everything about **Nepal Fire & Smoke Watch** so any AI coding assistant can immediately understand the architecture, contracts, current state, and constraints.

---

## 1. What This Project Is
A hackathon MVP for **forest fire risk forecasting and smoke-drift early warning in Nepal**:
- **Problem:** Nepal's mid-hills experience severe pre-monsoon forest fires (Jan–May), driving hazardous PM₂.₅ smoke into Kathmandu Valley and Terai cities. Existing portals (like Nepal's FFDMS / NASA FIRMS) only show *active* fires, not *upcoming* risk or where smoke will drift.
- **Solution:**
  1. **ML Fire-Risk Model (Person 1):** A `RandomForestClassifier(class_weight="balanced")` trained on a 0.5° grid over Nepal (61 cells in the current cached forecast) using weather, elevation, and engineered dry-spell features to predict 3-day fire probability.
  2. **Rule-Based Smoke Drift (Person 2):** Projects forecast 10 m wind (`drift = (wind_dir + 180) % 360`) from high-risk cells to flag if smoke is aimed within a 45° cone and 300 km of Kathmandu or major Terai cities, with ETA.
  3. **Nepali SMS & Map Dashboard (Person 2):** Flask API + Leaflet.js map with risk heatmap, FIRMS fire dots, wind/smoke overlays, `[Today | +1 | +2]` day slider, district drill-down, Nepali Unicode SMS preview, and model evaluation metrics.

---

## 2. Repository Structure (`Stark-Tech/`)

- `app.py` — Flask backend serving `static/index.html` and `/api/*` endpoints.
- `src/grid.py` — Generates the 0.5° Nepal grid (`61` cells with cell centers inside the simplified Nepal polygon) and maps each cell to its nearest Nepal district.
- `src/fetch_data.py` — Fetches/caches Open-Meteo historical weather and NASA FIRMS detections (supports `--fallback` synthetic data).
- `src/features.py` — Engineers dry-spell features (`rain_7d`, `rain_14d`, `rain_30d`, `days_since_rain`, `tmax_3d`, `month`) and attaches FIRMS labels.
- `src/train_eval.py` — Strict time-split training (`2023–2024` train, `2025` test), evaluates vs. `days_since_rain > 10` baseline, saves `models/fire_rf.joblib` and `data/metrics.json`.
- `src/predict_forecast.py` — Runs 3-day forecast (`past_days=30` + `forecast_days=3` or `--fallback`) and exports `data/forecast_risk.json` and `data/fires_today.json`.
- `src/smoke.py` — Rule-based smoke-drift engine (Haversine distance, initial bearing, 45° cone, 300 km range, ETA).
- `src/alerts.py` — Composes concise Nepali Unicode SMS alerts + English translations.
- `static/index.html` — Interactive Leaflet.js frontend dashboard.
- `tests/test_smoke.py` — 17 unit tests covering wind direction (`+180°` convention), geography, and Nepali SMS formatting.
- `data/` — JSON outputs consumed by `app.py`:
  - `forecast_risk.json`
  - `fires_today.json`
  - `metrics.json`

---

## 3. Shared Data Contracts

### `data/forecast_risk.json`
- `days`: list of 3 objects (`day_offset` `0`, `1`, `2`), each containing `date` and `cells`.
- Each cell has: `cell_id`, `lat`, `lon`, `district`, `risk_score` (0–1), `risk_band` (`"low"` bottom 70%, `"medium"` middle 20%, `"high"` top 10%), `wind_speed` (km/h), `wind_dir` (meteorological **FROM** degrees, 0–360°), `features`, and `top_reasons`.

### `data/fires_today.json`
- `date`, `source`, `fires` array (`lat`, `lon`, `brightness`, `confidence`, `acq_date`, `acq_time`).

### `data/metrics.json`
- `train_seasons`, `test_season`, `model_name`, `baseline_name`, `model_metrics` (`roc_auc`, `precision`, `recall`, `top_10_pct_hit_rate`, `base_fire_rate`), `baseline_metrics`, and `feature_importance`.

### Flask API Endpoints (`app.py`)
- `GET /api/risk?day=0..2`
- `GET /api/fires`
- `GET /api/wind?day=0..2`
- `GET /api/smoke?day=0..2`
- `GET /api/alert?day=0..2`
- `GET /api/metrics`

---

## 4. Current State & Known Quirks
- **Tests:** `pytest tests/test_smoke.py -v` passes **17/17** (also runnable via `python -m unittest discover -s tests -v`).
- **Model Metrics (current `data/metrics.json`, cached `--fallback` data):** `ROC-AUC = 0.8324` vs. `0.5305` (`days_since_rain > 10` baseline); Top-10% hit rate `0.0141` vs. `0.0035` base rate.
- **Live API Note:** Open-Meteo (`archive-api.open-meteo.com` / `api.open-meteo.com`) timed out on SSL handshake on the local network, and `VIIRS_SNPP_SP` returned `400 Bad Request` for `2023-01-01`. The pipeline and `Stark-Tech/data/` currently use `--fallback` data so the full app runs reliably offline.

---

## 5. Honest Limitations (State Upfront in Pitch/Code)
1. **Weather conditions, not ignition:** Most Nepali forest fires are human-ignited; the model maps favorable weather/fuel conditions, not human behavior.
2. **Satellite label gaps:** FIRMS misses fires under cloud cover or between satellite overpasses.
3. **Simplified smoke layer:** Geometric wind cone only; does **not** model terrain channeling, mixing height, or PM₂.₅ concentrations.
