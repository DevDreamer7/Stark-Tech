"""Engineer dry-spell features and attach REAL FIRMS fire labels per cell-day.

Labels come from real FIRMS detections (see live_data.fetch_firms_range) or
real BIPAD government fire alerts. No synthetic labels are made here.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

FEATURE_COLS = [
    "tmax",
    "rh_min",
    "precip",
    "wind_speed",
    "wind_dir",
    "soil_moist",
    "elevation",
    "rain_7d",
    "rain_14d",
    "rain_30d",
    "days_since_rain",
    "tmax_3d",
    "month",
]


def compute_days_since_rain(precip_series: pd.Series, threshold_mm: float = 1.0) -> list[int]:
    """Count consecutive days with precipitation below threshold_mm."""
    counts: list[int] = []
    streak = 0
    for val in precip_series.fillna(0.0):
        if val >= threshold_mm:
            streak = 0
        else:
            streak += 1
        counts.append(streak)
    return counts


def add_dry_spell_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling rainfall, days since rain, 3-day mean tmax, and month per cell."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["cell_id", "date"]).reset_index(drop=True)

    # Fill any occasional missing weather values per cell
    for col in ["tmax", "rh_min", "precip", "wind_speed", "wind_dir", "soil_moist"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df.groupby("cell_id")[col].ffill().bfill()
    df["precip"] = df["precip"].fillna(0.0)

    grouped = df.groupby("cell_id", group_keys=False)
    df["rain_7d"] = grouped["precip"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["rain_14d"] = grouped["precip"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["rain_30d"] = grouped["precip"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    df["tmax_3d"] = grouped["tmax"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["days_since_rain"] = grouped["precip"].transform(compute_days_since_rain)
    df["month"] = df["date"].dt.month
    df["season"] = df["date"].dt.year
    return df


def attach_firms_labels(cards_df: pd.DataFrame, firms_df: pd.DataFrame) -> pd.DataFrame:
    """Assign label=1 if at least one FIRMS detection fell inside (cell_id, date)."""
    cards_df = cards_df.copy()
    if firms_df.empty:
        cards_df["label"] = 0
        return cards_df

    firms = firms_df.copy()
    firms["cell_lat"] = (firms["latitude"].astype(float) * 2.0).round() / 2.0
    firms["cell_lon"] = (firms["longitude"].astype(float) * 2.0).round() / 2.0
    firms["cell_id"] = firms.apply(
        lambda r: f"{r['cell_lat']:.1f}_{r['cell_lon']:.1f}", axis=1
    )
    firms["date"] = pd.to_datetime(firms["acq_date"])

    fire_pairs = (
        firms[["cell_id", "date"]]
        .drop_duplicates()
        .assign(label=1)
    )
    cards_df = cards_df.merge(fire_pairs, on=["cell_id", "date"], how="left")
    cards_df["label"] = cards_df["label"].fillna(0).astype(int)
    return cards_df


def main() -> None:
    weather_path = DATA_DIR / "weather_history.csv"
    firms_path = DATA_DIR / "firms_history.csv"
    if not weather_path.exists() or not firms_path.exists():
        raise FileNotFoundError("Run src/fetch_data.py first to cache weather and FIRMS data.")

    weather_df = pd.read_csv(weather_path)
    firms_df = pd.read_csv(firms_path)

    cards_df = add_dry_spell_features(weather_df)
    # Keep Jan-May fire season (Dec was only for 30-day rolling warmup)
    cards_df = cards_df[cards_df["month"].isin([1, 2, 3, 4, 5])].copy()
    cards_df = attach_firms_labels(cards_df, firms_df)
    cards_df["date"] = cards_df["date"].dt.strftime("%Y-%m-%d")

    out_path = DATA_DIR / "training_cards.csv"
    cards_df.to_csv(out_path, index=False)
    pos = int(cards_df["label"].sum())
    print(
        f"Saved {len(cards_df)} situation cards to {out_path} "
        f"(positives={pos}, rate={pos / max(len(cards_df), 1):.3%})"
    )


if __name__ == "__main__":
    main()
