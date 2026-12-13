"""Run 3-day fire-risk forecast and export forecast_risk.json and fires_today.json."""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import pathlib
import time

import joblib
import numpy as np
import pandas as pd
import requests

from features import FEATURE_COLS, add_dry_spell_features

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
NEPAL_BBOX = "80.0,26.3,88.2,30.5"


def fetch_open_meteo_forecast(grid_df: pd.DataFrame, batch_size: int = 20) -> pd.DataFrame:
    """Fetch 30 past days + 3 forecast days from Open-Meteo for all grid cells."""
    all_frames: list[pd.DataFrame] = []
    for i in range(0, len(grid_df), batch_size):
        batch = grid_df.iloc[i : i + batch_size]
        lats = ",".join(f"{v:.2f}" for v in batch["lat"])
        lons = ",".join(f"{v:.2f}" for v in batch["lon"])

        params = {
            "latitude": lats,
            "longitude": lons,
            "past_days": 30,
            "forecast_days": 3,
            "daily": ",".join(
                [
                    "temperature_2m_max",
                    "relative_humidity_2m_min",
                    "precipitation_sum",
                    "wind_speed_10m_max",
                    "wind_direction_10m_dominant",
                ]
            ),
            "hourly": "soil_moisture_0_to_7cm",
            "timezone": "Asia/Kathmandu",
        }
        resp = requests.get(FORECAST_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload = [payload]

        for cell_row, item in zip(batch.itertuples(index=False), payload):
            daily = item["daily"]
            df_cell = pd.DataFrame(
                {
                    "cell_id": cell_row.cell_id,
                    "date": daily["time"],
                    "lat": cell_row.lat,
                    "lon": cell_row.lon,
                    "district": cell_row.district,
                    "elevation": float(item.get("elevation", 1000.0)),
                    "tmax": daily["temperature_2m_max"],
                    "rh_min": daily["relative_humidity_2m_min"],
                    "precip": daily["precipitation_sum"],
                    "wind_speed": daily["wind_speed_10m_max"],
                    "wind_dir": daily["wind_direction_10m_dominant"],
                }
            )
            hourly = item.get("hourly", {})
            if "time" in hourly and "soil_moisture_0_to_7cm" in hourly:
                h_df = pd.DataFrame(
                    {
                        "date": [t[:10] for t in hourly["time"]],
                        "soil_moist": hourly["soil_moisture_0_to_7cm"],
                    }
                )
                s_daily = h_df.groupby("date", as_index=False)["soil_moist"].mean()
                df_cell = df_cell.merge(s_daily, on="date", how="left")
            else:
                df_cell["soil_moist"] = 0.18

            all_frames.append(df_cell)
        time.sleep(0.3)

    return pd.concat(all_frames, ignore_index=True)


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
    """Return 3 concise human-readable drivers for a cell-day."""
    reasons = [
        f"days_since_rain: {int(row['days_since_rain'])} days",
        f"rain_30d: {round(float(row['rain_30d']), 1)} mm",
        f"rh_min: {round(float(row['rh_min']), 0):.0f}%",
        f"tmax: {round(float(row['tmax']), 1)} °C",
    ]
    return reasons[:3]


def fetch_fires_today(fallback: bool = False) -> dict:
    """Fetch today's FIRMS detections or build a fallback snapshot."""
    today_str = dt.date.today().isoformat()
    map_key = os.environ.get("FIRMS_MAP_KEY", "").strip()

    if not fallback and map_key:
        try:
            url = f"{FIRMS_AREA_URL}/{map_key}/VIIRS_SNPP_NRT/{NEPAL_BBOX}/1"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            text = resp.text.strip()
            fires = []
            if text and "latitude" in text.splitlines()[0]:
                df = pd.read_csv(io.StringIO(text))
                for r in df.itertuples(index=False):
                    fires.append(
                        {
                            "lat": round(float(r.latitude), 4),
                            "lon": round(float(r.longitude), 4),
                            "brightness": round(float(getattr(r, "bright_ti4", 330.0)), 1),
                            "confidence": str(getattr(r, "confidence", "nominal")),
                            "acq_date": str(getattr(r, "acq_date", today_str)),
                            "acq_time": str(getattr(r, "acq_time", "0745")).zfill(4),
                        }
                    )
            return {"date": today_str, "source": "NASA FIRMS VIIRS", "fires": fires}
        except Exception as exc:
            print(f"FIRMS live fetch failed ({exc}), using fallback fires.")

    firms_hist = DATA_DIR / "firms_history.csv"
    fires = []
    if firms_hist.exists():
        df = pd.read_csv(firms_hist).tail(25)
        for r in df.itertuples(index=False):
            fires.append(
                {
                    "lat": round(float(r.latitude), 4),
                    "lon": round(float(r.longitude), 4),
                    "brightness": round(float(getattr(r, "bright_ti4", 330.0)), 1),
                    "confidence": str(getattr(r, "confidence", "nominal")),
                    "acq_date": today_str,
                    "acq_time": str(getattr(r, "acq_time", "0745")).zfill(4),
                }
            )
    return {"date": today_str, "source": "NASA FIRMS VIIRS (cached fallback)", "fires": fires}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3-day fire-risk forecast JSON.")
    parser.add_argument("--fallback", action="store_true", help="Use cached weather history instead of live API")
    args = parser.parse_args()

    grid_df = pd.read_csv(DATA_DIR / "grid_nepal.csv")
    bundle = joblib.load(MODELS_DIR / "fire_rf.joblib")
    model = bundle["model"]
    feature_cols = bundle["features"]

    if args.fallback:
        w_hist = pd.read_csv(DATA_DIR / "weather_history.csv")
        w_hist = w_hist.merge(grid_df[["cell_id", "district"]], on="cell_id", how="left")
        # Take the last 33 days of the newest season (e.g. April peak)
        dates = sorted(w_hist["date"].unique())
        recent_dates = dates[-33:]
        raw_df = w_hist[w_hist["date"].isin(recent_dates)].copy()
        target_dates = sorted(raw_df["date"].unique())[-3:]
    else:
        raw_df = fetch_open_meteo_forecast(grid_df)
        target_dates = sorted(raw_df["date"].unique())[-3:]

    feat_df = add_dry_spell_features(raw_df)
    feat_df["date_str"] = feat_df["date"].dt.strftime("%Y-%m-%d")

    days_payload = []
    for day_offset, d_str in enumerate(target_dates):
        day_df = feat_df[feat_df["date_str"] == d_str].copy().reset_index(drop=True)
        X = day_df[feature_cols].fillna(0.0)
        scores = model.predict_proba(X)[:, 1]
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
                    },
                    "top_reasons": build_top_reasons(row),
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
        "days": days_payload,
    }
    forecast_path = DATA_DIR / "forecast_risk.json"
    forecast_path.write_text(json.dumps(forecast_out, indent=2), encoding="utf-8")
    print(f"Saved 3-day forecast -> {forecast_path}")

    fires_out = fetch_fires_today(fallback=args.fallback)
    fires_path = DATA_DIR / "fires_today.json"
    fires_path.write_text(json.dumps(fires_out, indent=2), encoding="utf-8")
    print(f"Saved today's fires ({len(fires_out['fires'])} points) -> {fires_path}")


if __name__ == "__main__":
    main()
