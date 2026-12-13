# Nepal Fire & Smoke Watch

An AI-powered forest fire risk forecasting and smoke-drift early-warning dashboard for Nepal.

- **ML Fire-Risk Forecast:** A `RandomForestClassifier` (`class_weight="balanced"`) trained on a 0.5° Nepal grid using NASA FIRMS active fire labels and Open-Meteo weather + engineered dry-spell features (`rain_7d`, `rain_14d`, `rain_30d`, `days_since_rain`, `tmax_3d`, `month`) to predict 3-day fire risk.
- **Rule-Based Smoke Drift:** Projects forecast 10 m wind (`drift = (wind_dir + 180) % 360`) from high-risk cells to flag whether smoke is aimed within a 45° cone and 300 km of Kathmandu or major Terai cities, with estimated arrival time (ETA).
- **Nepali SMS Alert & Map Dashboard:** Flask API + interactive Leaflet map with risk heatmap, today's FIRMS fire dots, wind/smoke overlays, `[Today | +1 | +2]` day slider, district drill-down, Nepali Unicode SMS preview, and model evaluation metrics.

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install pandas numpy scikit-learn requests joblib pytest

# Run smoke-drift & alert unit tests
.venv/bin/pytest tests/test_smoke.py -v

# Start the Flask dashboard
.venv/bin/python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Refreshing with Live NASA FIRMS & Open-Meteo Data

The `data/` directory includes cached JSONs so the app works offline out of the box. To retrain and generate a live 3-day forecast:

1. Request a free `MAP_KEY` from [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/area/).
2. Run the pipeline:
   ```bash
   export FIRMS_MAP_KEY="YOUR_KEY_HERE"
   .venv/bin/python src/grid.py
   .venv/bin/python src/fetch_data.py --years 2023 2024 2025
   .venv/bin/python src/features.py
   .venv/bin/python src/train_eval.py
   .venv/bin/python src/predict_forecast.py
   ```
   *(Use `--fallback` on `fetch_data.py` and `predict_forecast.py` if offline.)*

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/risk?day=0..2` | Grid cells with risk scores, bands (`low`/`medium`/`high`), districts, and top drivers |
| `GET /api/fires` | Today's FIRMS active fire detections |
| `GET /api/wind?day=0..2` | Wind speed, `wind_dir` (FROM), and `drift_dir` (TO) per cell |
| `GET /api/smoke?day=0..2` | Flagged smoke plumes toward target cities with distance and ETA |
| `GET /api/alert?day=0..2` | Composed Nepali Unicode SMS alert + English translation |
| `GET /api/metrics` | Time-split evaluation metrics (ROC-AUC, precision/recall, top-10% hit rate) vs. baseline |

---

## Limitations

- **Weather conditions, not ignition:** Most forest fires in Nepal are human-ignited; the model predicts where weather/fuel conditions favor fire, not who lights it.
- **Satellite label gaps:** NASA FIRMS can miss fires under heavy cloud cover or between satellite overpasses.
- **Simplified smoke layer:** Smoke drift uses a geometric wind cone and does not model terrain channeling, mixing height, or PM₂.₅ concentrations.
