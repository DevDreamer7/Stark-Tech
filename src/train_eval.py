"""Train the Random Forest fire-risk model and evaluate against the dry-spell baseline."""

from __future__ import annotations

import json
import pathlib

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score

try:
    from features import FEATURE_COLS
except ImportError:
    from .features import FEATURE_COLS

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def top_k_hit_rate(y_true: np.ndarray, scores: np.ndarray, k_frac: float = 0.10) -> float:
    """Fraction of the top-k_frac highest-scored cell-days that actually had a fire."""
    n_top = max(1, int(len(scores) * k_frac))
    top_idx = np.argsort(scores)[::-1][:n_top]
    return float(np.mean(y_true[top_idx]))


def main() -> None:
    cards_path = DATA_DIR / "training_cards.csv"
    if not cards_path.exists():
        raise FileNotFoundError("Run src/features.py first to create training_cards.csv.")

    df = pd.read_csv(cards_path)
    seasons = sorted(df["season"].unique().tolist())
    if len(seasons) < 2:
        raise ValueError(f"Need at least 2 seasons for a time split, found: {seasons}")

    test_season = seasons[-1]
    train_seasons = seasons[:-1]

    train_df = df[df["season"].isin(train_seasons)].copy()
    test_df = df[df["season"] == test_season].copy()

    X_train = train_df[FEATURE_COLS].fillna(0.0)
    y_train = train_df["label"].values
    X_test = test_df[FEATURE_COLS].fillna(0.0)
    y_test = test_df["label"].values

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    # Threshold at top 10% riskiest on test set (or 0.50 if preferred)
    thresh = float(np.quantile(y_prob, 0.90))
    y_pred = (y_prob >= thresh).astype(int)

    base_scores = test_df["days_since_rain"].fillna(0.0).values
    base_pred = (base_scores > 10).astype(int)

    model_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "top_10_pct_hit_rate": round(top_k_hit_rate(y_test, y_prob, 0.10), 4),
        "base_fire_rate": round(float(np.mean(y_test)), 4),
    }
    baseline_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, base_scores)), 4),
        "precision": round(float(precision_score(y_test, base_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, base_pred, zero_division=0)), 4),
        "top_10_pct_hit_rate": round(top_k_hit_rate(y_test, base_scores, 0.10), 4),
    }

    importances = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(FEATURE_COLS, model.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "fire_rf.joblib"
    joblib.dump({"model": model, "features": FEATURE_COLS}, model_path)

    metrics_payload = {
        "data_note": "Metrics from a model trained on real Open-Meteo archive weather + real FIRMS fire labels (or BIPAD alerts). See README for the exact run.",
        "train_seasons": [str(s) for s in train_seasons],
        "test_season": str(test_season),
        "model_name": "RandomForestClassifier (class_weight=balanced)",
        "baseline_name": "days_since_rain > 10",
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "feature_importance": importances,
    }
    metrics_path = DATA_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved model -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Model ROC-AUC: {model_metrics['roc_auc']} vs Baseline: {baseline_metrics['roc_auc']}")
    print(
        f"Top-10% hit rate: {model_metrics['top_10_pct_hit_rate']} "
        f"(base rate: {model_metrics['base_fire_rate']})"
    )


if __name__ == "__main__":
    main()
