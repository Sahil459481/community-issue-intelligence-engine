"""Geospatial hotspot detection using Haversine DBSCAN and grid aggregation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088


def detect_hotspots(
    df: pd.DataFrame,
    eps_km: float = 0.35,
    min_samples: int = 40,
    max_points: int = 35000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run proper Haversine DBSCAN on radian coordinates (never Euclidean on degrees!)."""
    geo = df[df["has_valid_coords"] & df["latitude"].notna() & df["longitude"].notna()].copy()
    total_valid = len(geo)
    if total_valid == 0:
        return pd.DataFrame(), {"hotspots_found": 0, "valid_coord_tickets": 0}

    sampled = False
    if len(geo) > max_points:
        geo = geo.sample(n=max_points, random_state=random_state).reset_index(drop=True)
        sampled = True

    coords_rad = np.radians(geo[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    eps_rad = eps_km / EARTH_RADIUS_KM

    model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree", n_jobs=-1)
    labels = model.fit_predict(coords_rad)
    geo["hotspot_id"] = labels

    clustered = geo[geo["hotspot_id"] != -1]
    noise_pct = float((labels == -1).mean() * 100.0)

    if len(clustered) == 0:
        summary = pd.DataFrame()
    else:
        summary = (
            clustered.groupby("hotspot_id", observed=True)
            .agg(
                ticket_count=("unique_key", "count"),
                latitude=("latitude", "median"),
                longitude=("longitude", "median"),
                borough=("borough", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
                community_board=("community_board", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
                top_issue_cluster=("cluster_label", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
                top_complaint_type=("complaint_type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
                median_resolution_hours=("resolution_hours", "median"),
                open_rate_pct=("is_open", lambda s: round(float(s.mean() * 100), 2)),
            )
            .reset_index()
            .sort_values("ticket_count", ascending=False)
            .reset_index(drop=True)
        )
        # Scale counts back up if DBSCAN ran on a random cap.
        scale = total_valid / len(geo) if sampled else 1.0
        summary["estimated_full_tickets"] = (summary["ticket_count"] * scale).round().astype(int)
        summary["hotspot_rank"] = np.arange(1, len(summary) + 1)

    stats = {
        "valid_coord_tickets": int(total_valid),
        "points_clustered_input": int(len(geo)),
        "sampled_for_dbscan": sampled,
        "eps_km": eps_km,
        "min_samples": min_samples,
        "hotspots_found": int(len(summary)),
        "noise_pct": round(noise_pct, 2),
        "hotspot_ticket_share_pct": round(float(100.0 - noise_pct), 2),
    }
    return summary, stats


def build_spatial_grid(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Aggregate ALL valid tickets into fine lat/lon grid cells for full-coverage maps."""
    geo = df[df["has_valid_coords"] & df["latitude"].notna() & df["longitude"].notna()].copy()
    geo["grid_lat"] = geo["latitude"].round(decimals)
    geo["grid_lon"] = geo["longitude"].round(decimals)

    grid = (
        geo.groupby(["grid_lat", "grid_lon"], observed=True)
        .agg(
            ticket_count=("unique_key", "count"),
            borough=("borough", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            top_issue_cluster=("cluster_label", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            median_resolution_hours=("resolution_hours", "median"),
            open_rate_pct=("is_open", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
        .sort_values("ticket_count", ascending=False)
        .reset_index(drop=True)
    )
    return grid


def run_hotspots(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run geospatial hotspot detection and save artifacts."""
    cfg = load_config(config_path)
    processed_dir: Path = cfg["paths"]["processed_dir"]
    artifacts_dir: Path = cfg["paths"]["artifacts_dir"]
    hcfg = cfg["hotspots"]

    df = pd.read_parquet(processed_dir / "ciie_enriched.parquet")
    logger.info("Running Haversine DBSCAN (eps=%.2f km, min_samples=%d)...", hcfg["eps_km"], hcfg["min_samples"])
    summary, stats = detect_hotspots(
        df,
        eps_km=float(hcfg["eps_km"]),
        min_samples=int(hcfg["min_samples"]),
        max_points=int(hcfg["max_points_for_dbscan"]),
        random_state=int(hcfg["random_state"]),
    )
    grid = build_spatial_grid(df, decimals=int(hcfg.get("grid_decimals", 3)))

    summary.to_parquet(artifacts_dir / "hotspots.parquet", index=False)
    grid.to_parquet(artifacts_dir / "spatial_grid.parquet", index=False)
    stats["grid_cells"] = int(len(grid))
    (artifacts_dir / "hotspots_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    logger.info("Found %d Haversine hotspots and %d spatial grid cells.", stats["hotspots_found"], stats["grid_cells"])
    return stats


if __name__ == "__main__":
    run_hotspots()
