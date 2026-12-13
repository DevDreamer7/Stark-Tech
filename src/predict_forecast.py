"""Run 3-day fire-risk forecast and export forecast_risk.json and fires_today.json.

Uses LIVE Open-Meteo weather only. If a real trained model file exists
(models/fire_rf.joblib, trained on real FIRMS/BIPAD labels) it is used;
otherwise a transparent dryness score from the live weather is used and
the file says so. No fake weather, no fake fires, ever.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

try:
    from features import FEATURE_COLS, add_dry_spell_features
    from grid import build_grid
    from live_data import fetch_weather_forecast, fetch_firms_today as _live_firms_today
except ImportError:  # run as src.predict_forecast
    from .features import FEATURE_COLS, add_dry_spell_features
    from .grid import build_grid
    from .live_data import fetch_weather_forecast, fetch_firms_today as _live_firms_today

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def _load_env_file():
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip())


_load_env_file()
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def assign_risk_bands(scores: np.ndarray) -> list[str]:
    """Assign high (top 10%), medium (next 20%), low (bottom 70%) per day."""
    p90 = float(np.quantile(scores, 0.90))
    p70 = float(np.quantile(scores, 0.70))
    bands = []
    for s in scores:
        if s >= p90:
            bands.append("high")
        elif s >= p70:
            bands.append("medium")
        else:
            bands.append("low")
    return bands


def build_top_reasons(row: pd.Series) -> list[str]:
    """Plain words for WHY this place is risky. Real Open-Meteo numbers only."""
    dry = int(row["days_since_rain"])
    rh = float(row["rh_min"]); t = float(row["tmax"])
    r30 = float(row["rain_30d"]); w = float(row["wind_speed"])
    rs = float(row["soil_moist"]) if pd.notna(row.get("soil_moist")) else None
    out = []
    out.append(f"no rain for {dry} days" if dry >= 10 else f"rain fell {dry} day(s) ago")
    out.append(f"only {round(r30,1)} mm rain in 30 days" if r30 < 5 else f"{round(r30,1)} mm rain in 30 days")
    out.append(f"low air wetness {round(rh)}%" if rh < 35 else f"air wetness {round(rh)}%")
    out.append(f"hot day {round(t,1)}C" if t >= 30 else f"day heat {round(t,1)}C")
    if rs is not None:
        out.append("dry ground" if rs < 0.22 else "ground has some wetness")
    out.append(f"wind {round(w)} km/h can push smoke and help fire spread" if w >= 12 else f"wind {round(w)} km/h")
    return out[:3]


def fetch_fires_today() -> dict:
    """Live NASA FIRMS points only. No key = clear error, no fake points."""
    return _live_firms_today()


def dryness_scores(df: pd.DataFrame) -> np.ndarray:
    """Transparent 0..1 dryness score from real live weather (no model file).

    Dry + hot + low humidity + long dry spell + dry soil raise the score;
    recent rain lowers it. Used only until a real trained model exists.
    """
    def clip01(x):
        return float(min(1.0, max(0.0, x)))
    out = []
    for _, r in df.iterrows():
        s = 0.0
        s += 0.30 * clip01(float(r.get("days_since_rain", 0)) / 21.0)
        s += 0.25 * clip01(1.0 - float(r.get("rh_min", 60) or 60) / 80.0)
        s += 0.20 * clip01((float(r.get("tmax_3d", 20) or 20) - 15.0) / 20.0)
        rain30 = float(r.get("rain_30d", 50) or 50)
        s += 0.15 * clip01(1.0 - rain30 / 80.0)
        soil = r.get("soil_moist")
        if soil is not None and soil == soil:
            s += 0.10 * clip01(1.0 - float(soil) / 0.35)
        else:
            s += 0.05
        out.append(clip01(s))
    return np.array(out, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3-day fire-risk forecast JSON.")
    args = parser.parse_args()

    grid_df = build_grid(step=0.5)
    model = None
    feature_cols = list(FEATURE_COLS)
    model_path = MODELS_DIR / "fire_rf.joblib"
    if model_path.exists():
        import joblib
        bundle = joblib.load(model_path)
        model = bundle["model"]
        feature_cols = list(bundle["features"])
        print(f"Using real trained model: {model_path}")
    else:
        print("No models/fire_rf.joblib found; using transparent dryness score on live weather (stated in output file).")

    # Real live weather only (Open-Meteo forecast + past 30 days).
    raw_df = fetch_weather_forecast(grid_df)

    target_dates = sorted(raw_df["date"].unique())[-3:]

    feat_df = add_dry_spell_features(raw_df)
    feat_df["date_str"] = feat_df["date"].dt.strftime("%Y-%m-%d")

    days_payload = []
    for day_offset, d_str in enumerate(target_dates):
        day_df = feat_df[feat_df["date_str"] == d_str].copy().reset_index(drop=True)
        if model is not None:
            X = day_df[feature_cols].fillna(0.0)
            scores = model.predict_proba(X)[:, 1]
        else:
            scores = dryness_scores(day_df)
        bands = assign_risk_bands(scores)

        cells_out = []
        for idx, row in day_df.iterrows():
            cells_out.append(
                {
                    "cell_id": row["cell_id"],
                    "lat": round(float(row["lat"]), 2),
                    "lon": round(float(row["lon"]), 2),
                    "district": str(row["district"]),
                    "risk_score": round(float(scores[idx]), 4),
                    "risk_band": bands[idx],
                    "wind_speed": round(float(row["wind_speed"]), 1),
                    "wind_dir": round(float(row["wind_dir"]), 1),
                    "features": {
                        "tmax": round(float(row["tmax"]), 1),
                        "rh_min": round(float(row["rh_min"]), 1),
                        "precip": round(float(row["precip"]), 2),
                        "rain_7d": round(float(row["rain_7d"]), 1),
                        "rain_14d": round(float(row["rain_14d"]), 1),
                        "rain_30d": round(float(row["rain_30d"]), 1),
                        "days_since_rain": int(row["days_since_rain"]),
                        "tmax_3d": round(float(row["tmax_3d"]), 1),
                        "soil_moist": round(float(row["soil_moist"]), 3),
                        "elevation": round(float(row["elevation"]), 1),
                        "pressure_mean": round(float(row["pressure_mean"]), 1) if "pressure_mean" in row and row["pressure_mean"] == row["pressure_mean"] else None,
                        "uv_max": round(float(row["uv_max"]), 1) if "uv_max" in row and row["uv_max"] == row["uv_max"] else None,
                        "cloud_mean": round(float(row["cloud_mean"]), 1) if "cloud_mean" in row and row["cloud_mean"] == row["cloud_mean"] else None,
                        "visibility_mean": round(float(row["visibility_mean"]), 1) if "visibility_mean" in row and row["visibility_mean"] == row["visibility_mean"] else None,
                    },
                    "top_reasons": build_top_reasons(row),
                    "why_risk": build_top_reasons(row),
                }
            )

        days_payload.append(
            {
                "day_offset": day_offset,
                "date": d_str,
                "cells": cells_out,
            }
        )

    forecast_out = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": ("Open-Meteo live forecast (api.open-meteo.com); "
                   + ("real trained model models/fire_rf.joblib" if model is not None else "transparent dryness score, no trained model file yet")
                   + "; fires: NASA FIRMS live only (empty without FIRMS_MAP_KEY)"),
        "days": days_payload,
    }
    forecast_path = DATA_DIR / "forecast_risk.json"
    forecast_path.write_text(json.dumps(forecast_out, indent=2), encoding="utf-8")
    print(f"Saved 3-day forecast -> {forecast_path}")

    try:
        fires_out = fetch_fires_today()
    except RuntimeError as exc:
        # No FIRMS key: write an honest empty file. Never fake points.
        fires_out = {"date": dt.date.today().isoformat(), "source": "not available (no FIRMS key)", "fires": []}
        print(f"Live fires off: {exc}")
    fires_path = DATA_DIR / "fires_today.json"
    fires_path.write_text(json.dumps(fires_out, indent=2), encoding="utf-8")
    print(f"Saved today's fires ({len(fires_out['fires'])} points) -> {fires_path}")


if __name__ == "__main__":
    main()
