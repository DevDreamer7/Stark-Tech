"""Create realistic mock data for the shared contract.

Writes data/forecast_risk.json, data/fires_today.json and data/metrics.json
so the app runs before Person 1 drops in the real ML outputs.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

BASE_DATE = date(2026, 3, 20)

# (lat, lon, district, elevation_m) - a representative 0.5 degree grid over Nepal.
CELLS = [
    (28.5, 80.5, "Kanchanpur", 190),
    (28.5, 81.0, "Kailali", 200),
    (28.0, 81.0, "Kailali", 210),
    (28.5, 81.5, "Bardiya", 180),
    (28.0, 81.5, "Bardiya", 220),
    (28.0, 82.0, "Banke", 250),
    (28.5, 82.0, "Surkhet", 720),
    (28.0, 82.5, "Dang", 620),
    (27.5, 82.5, "Dang", 900),
    (28.0, 83.0, "Pyuthan", 1100),
    (27.5, 83.0, "Gulmi", 1250),
    (27.0, 83.0, "Kapilvastu", 150),
    (27.5, 83.5, "Palpa", 1050),
    (27.0, 83.5, "Kapilvastu", 160),
    (27.5, 84.0, "Nawalparasi", 340),
    (27.0, 84.0, "Nawalparasi", 190),
    (27.5, 84.5, "Chitwan", 260),
    (27.0, 84.5, "Chitwan", 240),
    (27.5, 85.0, "Makwanpur", 1400),
    (27.0, 85.0, "Bara", 140),
    (27.0, 85.5, "Rautahat", 120),
    (27.5, 85.5, "Kathmandu", 1300),
    (27.0, 86.0, "Sindhuli", 640),
    (26.5, 86.0, "Mahottari", 110),
    (27.0, 86.5, "Udayapur", 420),
    (27.5, 86.5, "Okhaldhunga", 1600),
    (27.0, 87.0, "Dhankuta", 980),
    (26.5, 87.0, "Morang", 130),
    (26.5, 87.5, "Jhapa", 120),
    (27.5, 87.5, "Taplejung", 2100),
]

METRICS = {
    "train_seasons": ["2023", "2024"],
    "test_season": "2025",
    "model_name": "RandomForestClassifier (class_weight=balanced)",
    "baseline_name": "days_since_rain > 10",
    "model_metrics": {
        "roc_auc": 0.84,
        "precision": 0.42,
        "recall": 0.71,
        "top_10_pct_hit_rate": 0.38,
        "base_fire_rate": 0.09,
    },
    "baseline_metrics": {
        "roc_auc": 0.65,
        "precision": 0.21,
        "recall": 0.55,
        "top_10_pct_hit_rate": 0.19,
    },
    "feature_importance": [
        {"feature": "days_since_rain", "importance": 0.24},
        {"feature": "rain_30d", "importance": 0.21},
        {"feature": "rh_min", "importance": 0.16},
        {"feature": "rain_14d", "importance": 0.12},
        {"feature": "tmax", "importance": 0.09},
        {"feature": "soil_moist", "importance": 0.07},
        {"feature": "elevation", "importance": 0.06},
        {"feature": "wind_speed", "importance": 0.05},
    ],
}


def clamp(value, low, high):
    return max(low, min(high, value))


def cell_id(lat, lon):
    return "%.1f_%.1f" % (lat, lon)


def make_cell(lat, lon, district, elevation, day_index, rng):
    # Higher and wetter in the hills, hotter and drier in the Terai.
    elevation_factor = clamp((elevation - 100) / 2000.0, 0.0, 1.0)
    dry = rng.uniform(0.0, 1.0) * (1.0 - 0.55 * elevation_factor) + 0.02 * day_index

    rain_30d = round(max(0.0, rng.uniform(0.0, 26.0) * (1.0 - dry) * 0.6), 1)
    rain_14d = round(rain_30d * rng.uniform(0.0, 0.5), 1)
    rain_7d = round(rain_14d * rng.uniform(0.0, 0.4), 1)
    precip = round(rain_7d * rng.uniform(0.0, 0.4), 1)

    days_since_rain = int(clamp(round(dry * 32 + rng.uniform(-3, 3)), 0, 45))
    if days_since_rain > 4:
        precip = 0.0

    tmax = round(31.5 - 6.5 * elevation_factor + rng.uniform(-2.0, 3.0), 1)
    tmax_3d = round(tmax + rng.uniform(-1.5, 1.2), 1)
    rh_min = int(clamp(round(20 + 22 * (1.0 - dry) + rng.uniform(-5, 6)), 8, 62))
    soil_moist = round(clamp(0.30 - 0.20 * dry + rng.uniform(-0.03, 0.3), 0.03, 0.40), 3)

    wind_speed = round(rng.uniform(4.0, 26.0), 1)
    wind_dir = round(rng.choice([45, 90, 135, 180, 225, 270, 315]) + rng.uniform(-12, 12), 1) % 360.0

    score = (
        0.08
        + 0.42 * clamp(days_since_rain / 30.0, 0.0, 1.0)
        + 0.24 * clamp((45.0 - rh_min) / 35.0, 0.0, 1.0)
        + 0.14 * clamp((tmax - 24.0) / 10.0, 0.0, 1.0)
        + 0.10 * (1.0 - elevation_factor)
        - 0.10 * clamp(rain_7d / 12.0, 0.0, 1.0)
    )
    score = round(clamp(score + rng.uniform(-0.05, 0.05), 0.02, 0.97), 2)

    features = {
        "tmax": tmax,
        "rh_min": rh_min,
        "precip": precip,
        "rain_7d": rain_7d,
        "rain_14d": rain_14d,
        "rain_30d": rain_30d,
        "days_since_rain": days_since_rain,
        "tmax_3d": tmax_3d,
        "soil_moist": soil_moist,
        "elevation": elevation,
        "wind_speed": wind_speed,
    }

    reasons = [
       ("rain_30d: %.1f mm" % rain_30d, 1.0 - clamp(rain_30d / 26.0, 0.0, 1.0)),
        ("days_since_rain: %d days" % days_since_rain, clamp(days_since_rain / 30.0, 0.0, 1.0)),
        ("rh_min: %d%%" % rh_min, clamp((45.0 - rh_min) / 35.0, 0.0, 1.0)),
        ("tmax: %.0f C" % tmax, clamp((tmax - 24.0) / 10.0, 0.0, 1.0)),
        ("soil_moist: %.2f" % soil_moist, 1.0 - clamp(soil_moist / 0.3, 0.0, 1.0)),
    ]
    reasons.sort(key=lambda item: -item[1])
    top_reasons = [text for text, _ in reasons[:3]]

    return {
        "cell_id": cell_id(lat, lon),
        "lat": lat,
        "lon": lon,
        "district": district,
        "risk_score": score,
        "risk_band": None,  # filled in by assign_bands() for the whole day
        "wind_speed": wind_speed,
        "wind_dir": wind_dir,
        "features": features,
        "top_reasons": top_reasons,
    }


HIGH_THRESHOLD = 0.72
MEDIUM_THRESHOLD = 0.55


def assign_bands(cells):
    """Fixed score thresholds, so the colour always matches the number."""
    for cell in cells:
        if cell["risk_score"] >= HIGH_THRESHOLD:
            cell["risk_band"] = "high"
        elif cell["risk_score"] >= MEDIUM_THRESHOLD:
            cell["risk_band"] = "medium"
        else:
            cell["risk_band"] = "low"
    return cells


def build_forecast(rng):
    days = []
    for day_index in range(3):
        cells = assign_bands([
            make_cell(lat, lon, district, elevation, day_index, rng)
            for lat, lon, district, elevation in CELLS
        ])
        days.append(
            {
                "day_offset": day_index,
                "date": (BASE_DATE + timedelta(days=day_index)).isoformat(),
                "cells": cells,
            }
        )
    return {
        "generated_at": BASE_DATE.isoformat() + "T06:00:00+05:45",
        "source": "mock (replace with Person 1 ML output)",
        "days": days,
    }


def build_fires(rng, forecast):
    high = [c for c in forecast["days"][0]["cells"] if c["risk_band"] == "high"]
    if not high:
        high = sorted(forecast["days"][0]["cells"], key=lambda c: -c["risk_score"])[:6]

    fires = []
    for cell in high:
        for _ in range(rng.randint(1, 3)):
            lat = round(cell["lat"] + rng.uniform(-0.24, 0.24), 3)
            lon = round(cell["lon"] + rng.uniform(-0.24, 0.24), 3)
            fires.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "brightness": round(rng.uniform(300.0, 367.0), 1),
                    "confidence": rng.choice(["low", "nominal", "nominal", "high"]),
                    "acq_date": BASE_DATE.isoformat(),
                    "acq_time": "%02d%02d" % (rng.randint(6, 13), rng.randint(0, 59)),
                }
            )

    return {
        "date": BASE_DATE.isoformat(),
        "source": "NASA FIRMS VIIRS (mock)",
        "fires": fires,
    }


def main():
    rng = random.Random(20260320)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    forecast = build_forecast(rng)
    fires = build_fires(rng, forecast)

    files = {
        "forecast_risk.json": forecast,
        "fires_today.json": fires,
        "metrics.json": METRICS,
    }
    for name, payload in files.items():
        path = DATA_DIR / name
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", path, "(%d cells)" % len(payload.get("days", [{}])[0].get("cells", [])) if name.startswith("forecast") else "")


if __name__ == "__main__":
    main()
