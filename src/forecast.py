"""Weekly complaint volume forecasting with honest chronological backtesting.

Fixes the original roadmap mistake of blindly running Prophet on 11 monthly
points (insufficient for yearly seasonality). Uses COMPLETE weekly buckets,
holds out the last N weeks, benchmarks multiple baselines (Naive, Moving Average,
Linear Drift, Exponential Smoothing), and selects the actual winner on WAPE/MAE.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and WAPE (robust alternative to MAPE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "wape_pct": round(wape, 2)}


def _build_complete_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tickets into full 7-day Monday-start weeks only (drops partial boundary weeks)."""
    min_dt = df["created_date"].min().normalize()
    max_dt = df["created_date"].max().normalize()

    weekly = (
        df.groupby("created_week", observed=True)["unique_key"]
        .count()
        .reset_index()
        .rename(columns={"created_week": "week_start", "unique_key": "ticket_count"})
        .sort_values("week_start")
    )
    weekly["week_end"] = weekly["week_start"] + pd.Timedelta(days=6)
    # Keep strictly complete 7-day weeks inside the observed date range.
    complete = weekly[(weekly["week_start"] >= min_dt) & (weekly["week_end"] <= max_dt)].reset_index(drop=True)
    return complete[["week_start", "ticket_count"]]


def _fit_predict_models(train: np.ndarray, horizon: int, try_prophet: bool = False, train_dates: pd.Series | None = None) -> dict[str, np.ndarray]:
    """Fit simple transparent baselines + ETS (and optionally Prophet)."""
    preds: dict[str, np.ndarray] = {}

    # 1. Naive last-value baseline
    preds["Naive (Last Week)"] = np.repeat(train[-1], horizon)

    # 2. 4-week moving average baseline
    ma_val = float(np.mean(train[-min(4, len(train)):]))
    preds["Moving Average (4-wk)"] = np.repeat(ma_val, horizon)

    # 3. Linear drift baseline
    if len(train) >= 2:
        slope = (train[-1] - train[0]) / (len(train) - 1)
        preds["Linear Drift"] = np.maximum(0.0, train[-1] + slope * np.arange(1, horizon + 1))

    # 4. Holt's damped linear trend Exponential Smoothing (ETS)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ets = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            ).fit(optimized=True)
            preds["ETS (Damped Trend)"] = np.maximum(0.0, np.asarray(ets.forecast(horizon), dtype=np.float64))
    except Exception as exc:
        logger.warning("ETS fit failed: %s", exc)

    # 5. Optional Prophet benchmark
    if try_prophet and train_dates is not None:
        try:
            from prophet import Prophet

            p_df = pd.DataFrame({"ds": pd.to_datetime(train_dates), "y": train})
            m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
            m.fit(p_df)
            future = m.make_future_dataframe(periods=horizon, freq="W-MON")
            fc = m.predict(future).tail(horizon)["yhat"].to_numpy(dtype=np.float64)
            preds["Prophet (No Yearly Seasonality)"] = np.maximum(0.0, fc)
        except Exception as exc:
            logger.warning("Prophet fit skipped/failed: %s", exc)

    return preds


def run_forecast(config_path: str | Path | None = None) -> dict[str, Any]:
    """Backtest weekly complaint forecasts and generate forward horizon projections."""
    cfg = load_config(config_path)
    processed_dir: Path = cfg["paths"]["processed_dir"]
    artifacts_dir: Path = cfg["paths"]["artifacts_dir"]
    fcfg = cfg["forecast"]

    df = pd.read_parquet(processed_dir / "ciie_enriched.parquet")
    weekly = _build_complete_weekly_series(df)

    test_weeks = int(fcfg["test_weeks"])
    horizon_weeks = int(fcfg["horizon_weeks"])
    try_prophet = bool(fcfg.get("try_prophet", False))

    if len(weekly) < test_weeks + int(fcfg["min_train_weeks"]):
        raise ValueError(f"Not enough complete weeks ({len(weekly)}) for {test_weeks}-week holdout.")

    train_df = weekly.iloc[:-test_weeks].copy()
    test_df = weekly.iloc[-test_weeks:].copy()

    y_train = train_df["ticket_count"].to_numpy(dtype=np.float64)
    y_test = test_df["ticket_count"].to_numpy(dtype=np.float64)

    holdout_preds = _fit_predict_models(y_train, test_weeks, try_prophet=try_prophet, train_dates=train_df["week_start"])
    leaderboard: list[dict[str, Any]] = []
    for model_name, pred in holdout_preds.items():
        m = compute_metrics(y_test, pred)
        leaderboard.append({"model": model_name, **m})

    leaderboard.sort(key=lambda r: (r["wape_pct"], r["mae"]))
    winner = leaderboard[0]["model"]
    winner_metrics = leaderboard[0]

    # Refit all models on full history for forward forecast using the winning model.
    y_full = weekly["ticket_count"].to_numpy(dtype=np.float64)
    future_preds = _fit_predict_models(y_full, horizon_weeks, try_prophet=try_prophet, train_dates=weekly["week_start"])
    future_dates = pd.date_range(
        start=weekly["week_start"].iloc[-1] + pd.Timedelta(days=7),
        periods=horizon_weeks,
        freq="7D",
    )

    # Approximate 90% residual-based prediction interval from holdout RMSE.
    resid_rmse = float(winner_metrics["rmse"])
    steps = np.sqrt(np.arange(1, horizon_weeks + 1))
    fc_vals = future_preds[winner]
    forecast_df = pd.DataFrame(
        {
            "week_start": future_dates,
            "forecast_tickets": np.round(fc_vals).astype(int),
            "lower_90": np.maximum(0, np.round(fc_vals - 1.645 * resid_rmse * steps)).astype(int),
            "upper_90": np.round(fc_vals + 1.645 * resid_rmse * steps).astype(int),
            "model": winner,
        }
    )

    # Backtest chart table.
    backtest_df = test_df.copy()
    backtest_df["predicted_tickets"] = np.round(holdout_preds[winner]).astype(int)
    backtest_df["model"] = winner

    # Also compute top-5 issue cluster weekly histories for dashboard drill-down.
    top_clusters = df["cluster_label"].value_counts().head(5).index.tolist()
    valid_weeks = set(weekly["week_start"])
    cluster_weekly = (
        df[df["cluster_label"].isin(top_clusters) & df["created_week"].isin(valid_weeks)]
        .groupby(["created_week", "cluster_label"], observed=True)["unique_key"]
        .count()
        .reset_index()
        .rename(columns={"created_week": "week_start", "unique_key": "ticket_count"})
    )

    weekly.to_parquet(artifacts_dir / "weekly_history.parquet", index=False)
    backtest_df.to_parquet(artifacts_dir / "forecast_backtest.parquet", index=False)
    forecast_df.to_parquet(artifacts_dir / "forecast_future.parquet", index=False)
    cluster_weekly.to_parquet(artifacts_dir / "cluster_weekly.parquet", index=False)

    report = {
        "complete_weeks_total": int(len(weekly)),
        "train_weeks": int(len(train_df)),
        "test_weeks": int(len(test_df)),
        "horizon_weeks": horizon_weeks,
        "selected_model": winner,
        "selected_metrics": winner_metrics,
        "leaderboard": leaderboard,
        "caveat": (
            "Dataset covers 11 months (Jan–Nov 2026), which is < 2 annual cycles. "
            "Yearly seasonality cannot be reliably learned yet; weekly baselines and "
            "damped ETS are therefore evaluated honestly on an out-of-time holdout."
        ),
    }
    (artifacts_dir / "forecast_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Forecast winner: %s | WAPE=%.2f%% | MAE=%.1f", winner, winner_metrics["wape_pct"], winner_metrics["mae"])
    return report


if __name__ == "__main__":
    run_forecast()
