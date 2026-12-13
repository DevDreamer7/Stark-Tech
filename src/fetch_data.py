"""Fetch and cache NASA FIRMS fire detections and Open-Meteo historical weather."""

from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import pathlib
import time

import numpy as np
import pandas as pd
import requests

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
NEPAL_BBOX = "80.0,26.3,88.2,30.5"  # west,south,east,north


def _get_with_retry(url: str, params: dict, timeout: int = 60, max_retries: int = 5) -> requests.Response:
    """GET with exponential backoff on HTTP 429 rate limits."""
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp
        wait_s = int(resp.headers.get("Retry-After", 10 * (attempt + 1)))
        print(f"Rate limited (429), waiting {wait_s}s before retry {attempt + 1}/{max_retries}...")
        time.sleep(wait_s)
    resp.raise_for_status()
    return resp


def fetch_open_meteo_season(
    grid_df: pd.DataFrame, year: int, batch_size: int = 10
) -> pd.DataFrame:
    """Fetch Dec 1 (year-1) to May 31 (year) daily weather + elevation for all grid cells."""
    start_date = f"{year - 1}-12-01"
    end_date = f"{year}-05-31"
    all_frames: list[pd.DataFrame] = []

    for i in range(0, len(grid_df), batch_size):
        batch = grid_df.iloc[i : i + batch_size]
        lats = ",".join(f"{v:.2f}" for v in batch["lat"])
        lons = ",".join(f"{v:.2f}" for v in batch["lon"])

        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": start_date,
            "end_date": end_date,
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
        resp = _get_with_retry(ARCHIVE_URL, params=params, timeout=60)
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
                df_cell["soil_moist"] = 0.20

            all_frames.append(df_cell)
        time.sleep(2.5)

    return pd.concat(all_frames, ignore_index=True)


def fetch_firms_season(map_key: str, year: int, source: str = "VIIRS_SNPP_SP") -> pd.DataFrame:
    """Fetch Jan 1 - May 31 FIRMS detections in 10-day chunks for Nepal."""
    start = dt.date(year, 1, 1)
    end = dt.date(year, 5, 31)
    chunks: list[pd.DataFrame] = []
    cur = start

    while cur <= end:
        days = min(10, (end - cur).days + 1)
        url = f"{FIRMS_AREA_URL}/{map_key}/{source}/{NEPAL_BBOX}/{days}/{cur.isoformat()}"
        resp = requests.get(url, timeout=45)
        resp.raise_for_status()
        text = resp.text.strip()
        if text and "latitude" in text.splitlines()[0]:
            df_chunk = pd.read_csv(io.StringIO(text))
            if not df_chunk.empty:
                chunks.append(df_chunk)
        cur += dt.timedelta(days=days)
        time.sleep(0.25)

    if not chunks:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date", "acq_time", "confidence", "bright_ti4"])
    return pd.concat(chunks, ignore_index=True)


def generate_fallback_data(grid_df: pd.DataFrame, years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic Nepal fire-season weather & FIRMS data when offline."""
    rng = np.random.default_rng(42)
    weather_rows = []
    fire_rows = []

    for year in years:
        dates = pd.date_range(f"{year - 1}-12-01", f"{year}-05-31", freq="D")
        for cell in grid_df.itertuples(index=False):
            elev = max(100.0, 200.0 + (cell.lat - 26.5) * 900.0 + rng.normal(0, 150))
            for d in dates:
                month = d.month
                season_m = 0 if month == 12 else month
                base_temp = 16.0 + 3.8 * season_m - (elev / 1000.0) * 4.5
                tmax = float(np.clip(base_temp + rng.normal(0, 2.5), 5.0, 42.0))
                rain_prob = 0.08 if month in (12, 1, 2, 3) else (0.14 if month == 4 else 0.30)
                precip = float(rng.exponential(8.0)) if rng.random() < rain_prob else 0.0
                rh_min = float(np.clip(55.0 - (tmax - 20.0) * 1.4 + (18.0 if precip > 0 else 0.0) + rng.normal(0, 6), 10.0, 95.0))
                soil_moist = float(np.clip(0.28 - 0.03 * max(0, month - 2) + (0.08 if precip > 1 else 0.0) + rng.normal(0, 0.02), 0.05, 0.45))
                wind_speed = float(np.clip(8.0 + rng.normal(4, 3), 2.0, 35.0))
                wind_dir = float((225.0 + rng.normal(0, 35)) % 360.0)

                weather_rows.append(
                    {
                        "cell_id": cell.cell_id,
                        "date": d.strftime("%Y-%m-%d"),
                        "lat": cell.lat,
                        "lon": cell.lon,
                        "elevation": round(elev, 1),
                        "tmax": round(tmax, 1),
                        "rh_min": round(rh_min, 1),
                        "precip": round(precip, 2),
                        "wind_speed": round(wind_speed, 1),
                        "wind_dir": round(wind_dir, 1),
                        "soil_moist": round(soil_moist, 3),
                    }
                )

                # Fire probability driven by heat, low humidity, low soil moisture, peak Mar-Apr
                if 1 <= month <= 5:
                    logit = -4.2 + 0.11 * (tmax - 25.0) - 0.06 * (rh_min - 25.0) - 4.0 * (soil_moist - 0.15)
                    if month in (3, 4):
                        logit += 1.0
                    if precip >= 1.0:
                        logit -= 2.5
                    prob = 1.0 / (1.0 + np.exp(-logit))
                    if rng.random() < prob:
                        fire_rows.append(
                            {
                                "latitude": round(cell.lat + rng.uniform(-0.2, 0.2), 4),
                                "longitude": round(cell.lon + rng.uniform(-0.2, 0.2), 4),
                                "acq_date": d.strftime("%Y-%m-%d"),
                                "acq_time": "0745",
                                "confidence": "nominal",
                                "bright_ti4": round(float(rng.uniform(315, 360)), 1),
                            }
                        )

    return pd.DataFrame(weather_rows), pd.DataFrame(fire_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and cache fire & weather data.")
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025])
    parser.add_argument("--firms-csv", type=str, default=None, help="Optional local FIRMS CSV path")
    parser.add_argument("--fallback", action="store_true", help="Generate offline synthetic fallback data")
    args = parser.parse_args()

    grid_path = DATA_DIR / "grid_nepal.csv"
    if not grid_path.exists():
        raise FileNotFoundError(f"Run src/grid.py first to create {grid_path}")
    grid_df = pd.read_csv(grid_path)

    weather_out = DATA_DIR / "weather_history.csv"
    firms_out = DATA_DIR / "firms_history.csv"

    if args.fallback:
        print("Generating offline fallback weather & FIRMS data...")
        w_df, f_df = generate_fallback_data(grid_df, args.years)
        w_df.to_csv(weather_out, index=False)
        f_df.to_csv(firms_out, index=False)
        print(f"Saved fallback weather ({len(w_df)} rows) -> {weather_out}")
        print(f"Saved fallback FIRMS ({len(f_df)} rows) -> {firms_out}")
        return

    if not weather_out.exists():
        print(f"Fetching Open-Meteo historical weather for years {args.years}...")
        w_frames = [fetch_open_meteo_season(grid_df, y) for y in args.years]
        w_df = pd.concat(w_frames, ignore_index=True)
        w_df.to_csv(weather_out, index=False)
        print(f"Saved weather ({len(w_df)} rows) -> {weather_out}")
    else:
        print(f"Using cached weather: {weather_out}")

    if args.firms_csv:
        f_df = pd.read_csv(args.firms_csv)
        f_df.to_csv(firms_out, index=False)
        print(f"Copied local FIRMS CSV ({len(f_df)} rows) -> {firms_out}")
    elif not firms_out.exists():
        map_key = os.environ.get("FIRMS_MAP_KEY", "").strip()
        if not map_key:
            print("WARNING: FIRMS_MAP_KEY not set and no --firms-csv provided. Generating fallback FIRMS labels only.")
            _, f_df = generate_fallback_data(grid_df, args.years)
        else:
            print(f"Fetching NASA FIRMS detections for years {args.years}...")
            f_frames = [fetch_firms_season(map_key, y) for y in args.years]
            f_df = pd.concat(f_frames, ignore_index=True)
        f_df.to_csv(firms_out, index=False)
        print(f"Saved FIRMS ({len(f_df)} rows) -> {firms_out}")
    else:
        print(f"Using cached FIRMS: {firms_out}")


if __name__ == "__main__":
    main()
