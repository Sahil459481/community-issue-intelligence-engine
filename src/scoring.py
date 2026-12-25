"""Explainable Community Board Risk Score with weight-sensitivity validation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _robust_minmax(series: pd.Series) -> pd.Series:
    """Scale values to [0, 1] using 5th–95th percentile clipping to limit outlier dominance."""
    s = series.astype(float).fillna(series.median() if series.notna().any() else 0.0)
    lo = float(s.quantile(0.05))
    hi = float(s.quantile(0.95))
    if np.isclose(hi, lo):
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return ((s.clip(lo, hi) - lo) / (hi - lo)).clip(0.0, 1.0)


def compute_risk_scores(
    df: pd.DataFrame,
    weights: dict[str, float],
    min_board_tickets: int = 100,
    trend_window_days: int = 60,
    sensitivity_trials: int = 200,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 0–100 Community Board risk scores and verify rank stability."""
    work = df[df["community_board"].notna()].copy()
    max_date = work["created_date"].max()
    min_date = work["created_date"].min()
    total_days = max(1.0, (max_date - min_date).total_seconds() / 86400.0)

    recent_start = max_date - pd.Timedelta(days=trend_window_days)
    prev_start = recent_start - pd.Timedelta(days=trend_window_days)

    work["period"] = np.select(
        [
            work["created_date"] > recent_start,
            (work["created_date"] > prev_start) & (work["created_date"] <= recent_start),
        ],
        ["recent", "prev"],
        default="earlier",
    )

    counts = work.groupby(["community_board", "period"], observed=True)["unique_key"].count().unstack(fill_value=0)
    for col in ("recent", "prev"):
        if col not in counts.columns:
            counts[col] = 0

    agg = (
        work.groupby("community_board", observed=True)
        .agg(
            ticket_count=("unique_key", "count"),
            borough=("borough", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            median_resolution_hours=("resolution_hours", "median"),
            p90_resolution_hours=("resolution_hours", lambda s: s.quantile(0.90) if s.notna().any() else np.nan),
            open_backlog_rate=("is_open", "mean"),
            top_issue_cluster=("cluster_label", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            top_complaint_type=("complaint_type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            top_agency=("agency", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
        )
        .reset_index()
    )

    agg = agg.merge(counts[["recent", "prev"]], on="community_board", how="left")
    dropped_low_vol = int((agg["ticket_count"] < min_board_tickets).sum())
    agg = agg[agg["ticket_count"] >= min_board_tickets].copy()

    agg["volume_per_day"] = agg["ticket_count"] / total_days
    # Smoothed percentage growth to avoid division-by-zero blowups on small denominators.
    agg["recent_growth_pct"] = ((agg["recent"] - agg["prev"]) / (agg["prev"] + 10.0) * 100.0).round(2)
    agg["open_backlog_pct"] = (agg["open_backlog_rate"] * 100.0).round(2)

    # Normalized [0, 1] component scores.
    norm_cols = {
        "volume_per_day": _robust_minmax(agg["volume_per_day"]),
        "recent_growth": _robust_minmax(agg["recent_growth_pct"]),
        "median_resolution_hours": _robust_minmax(agg["median_resolution_hours"]),
        "open_backlog_rate": _robust_minmax(agg["open_backlog_rate"]),
    }

    w_sum = sum(float(v) for v in weights.values())
    norm_w = {k: float(v) / w_sum for k, v in weights.items()}

    score = np.zeros(len(agg), dtype=np.float64)
    for key, series in norm_cols.items():
        agg[f"score_{key}"] = (series * 100.0).round(2)
        score += norm_w[key] * series.to_numpy(dtype=np.float64)

    agg["risk_score"] = (score * 100.0).round(2)
    agg = agg.sort_values("risk_score", ascending=False).reset_index(drop=True)
    agg["risk_rank"] = np.arange(1, len(agg) + 1)

    agg["risk_tier"] = pd.cut(
        agg["risk_score"],
        bins=[-1, 45, 65, 101],
        labels=["Low", "Moderate", "High"],
    ).astype(str)

    # Sensitivity analysis: perturb weights via Dirichlet around base weights and measure Spearman rho.
    rng = np.random.default_rng(random_state)
    keys = list(norm_cols.keys())
    M = np.column_stack([norm_cols[k].to_numpy(dtype=np.float64) for k in keys])
    base_vec = np.array([norm_w[k] for k in keys], dtype=np.float64)
    base_scores = M @ base_vec

    rhos: list[float] = []
    top10_base = set(np.argsort(base_scores)[-10:])
    top10_overlaps: list[float] = []

    if len(agg) >= 5:
        alpha = np.maximum(base_vec * 20.0, 1.0)
        for _ in range(sensitivity_trials):
            w_trial = rng.dirichlet(alpha)
            s_trial = M @ w_trial
            rho = spearmanr(base_scores, s_trial).statistic
            if not np.isnan(rho):
                rhos.append(float(rho))
            top10_trial = set(np.argsort(s_trial)[-10:])
            top10_overlaps.append(len(top10_base & top10_trial) / min(10, len(agg)))

    report = {
        "community_boards_scored": int(len(agg)),
        "community_boards_excluded_low_volume": dropped_low_vol,
        "min_board_tickets": min_board_tickets,
        "trend_window_days": trend_window_days,
        "normalized_weights": {k: round(v, 4) for k, v in norm_w.items()},
        "sensitivity_trials": sensitivity_trials,
        "spearman_rho_median": round(float(np.median(rhos)), 4) if rhos else None,
        "spearman_rho_p05": round(float(np.quantile(rhos, 0.05)), 4) if rhos else None,
        "top10_overlap_mean": round(float(np.mean(top10_overlaps)), 4) if top10_overlaps else None,
        "caveat": (
            "Community Board scores are NOT normalized by residential population "
            "unless census data is joined; high-density/commercial districts naturally "
            "score higher on volume_per_day."
        ),
    }

    return agg, report


def run_scoring(config_path: str | Path | None = None) -> dict[str, Any]:
    """Compute Community Board risk scores and write artifacts."""
    cfg = load_config(config_path)
    processed_dir: Path = cfg["paths"]["processed_dir"]
    artifacts_dir: Path = cfg["paths"]["artifacts_dir"]
    scfg = cfg["scoring"]

    df = pd.read_parquet(processed_dir / "ciie_enriched.parquet")
    risk_df, report = compute_risk_scores(
        df,
        weights=scfg["weights"],
        min_board_tickets=int(scfg["min_board_tickets"]),
        trend_window_days=int(scfg["trend_window_days"]),
        sensitivity_trials=int(scfg["sensitivity_trials"]),
        random_state=int(scfg["random_state"]),
    )

    risk_df.to_parquet(artifacts_dir / "risk_scores.parquet", index=False)
    (artifacts_dir / "scoring_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Scored %d Community Boards | Spearman stability median=%.3f (p05=%.3f)",
        report["community_boards_scored"],
        report["spearman_rho_median"] or 0.0,
        report["spearman_rho_p05"] or 0.0,
    )
    return report


if __name__ == "__main__":
    run_scoring()
