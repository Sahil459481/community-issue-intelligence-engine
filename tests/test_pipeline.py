"""Unit tests verifying core data-integrity and modeling invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecast import compute_metrics
from src.hotspots import build_spatial_grid, detect_hotspots
from src.ingest import build_issue_text
from src.recommendations import build_recommendations
from src.scoring import compute_risk_scores


def test_build_issue_text_removes_stutter() -> None:
    assert build_issue_text("Graffiti", "Graffiti") == "Graffiti"
    assert build_issue_text("DOOR/WINDOW", "DOOR") == "DOOR / WINDOW"
    out = build_issue_text("Noise - Residential", "Loud Music/Party")
    assert "Noise - Residential" in out and "Loud Music / Party" in out


def test_build_issue_text_includes_meaningful_details() -> None:
    out = build_issue_text("HEAT/HOT WATER", "ENTIRE BUILDING", "NO HEAT")
    assert "NO HEAT" in out
    out_skip = build_issue_text("HEAT/HOT WATER", "ENTIRE BUILDING", "Unspecified")
    assert "Unspecified" not in out_skip


def test_detect_hotspots_haversine_finds_tight_cluster() -> None:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "unique_key": np.arange(n),
            "has_valid_coords": True,
            "latitude": 40.75 + rng.normal(0, 0.0005, n),
            "longitude": -73.98 + rng.normal(0, 0.0005, n),
            "borough": "MANHATTAN",
            "community_board": "05 MANHATTAN",
            "cluster_label": "Illegal Parking / Blocked",
            "complaint_type": "Illegal Parking",
            "resolution_hours": 2.5,
            "is_open": False,
        }
    )
    summary, stats = detect_hotspots(df, eps_km=0.35, min_samples=20, max_points=100)
    assert stats["hotspots_found"] == 1
    assert summary["ticket_count"].iloc[0] == n
    grid = build_spatial_grid(df, decimals=3)
    assert grid["ticket_count"].sum() == n


def test_risk_scoring_bounds_and_sensitivity() -> None:
    dates = pd.date_range("2026-01-01", "2026-11-30", freq="D")
    rows = []
    uid = 0
    for i in range(6):
        n_tickets = 120 + i * 35
        picked = np.random.default_rng(i).choice(dates, size=n_tickets)
        for dt in picked:
            rows.append(
                {
                    "unique_key": uid,
                    "created_date": dt,
                    "borough": "BROOKLYN",
                    "community_board": f"0{i+1} BROOKLYN",
                    "resolution_hours": 5.0 + i * 15.0,
                    "is_open": (uid % (10 - i) == 0),
                    "cluster_label": "Noise / Music",
                    "complaint_type": "Noise - Residential",
                    "agency": "NYPD",
                    "latitude": 40.68 + i * 0.01,
                    "longitude": -73.95,
                }
            )
            uid += 1
    df = pd.DataFrame(rows)
    weights = {
        "volume_per_day": 0.30,
        "recent_growth": 0.25,
        "median_resolution_hours": 0.25,
        "open_backlog_rate": 0.20,
    }
    scored, report = compute_risk_scores(df, weights=weights, min_board_tickets=50, sensitivity_trials=50)
    assert len(scored) == 6
    assert scored["risk_score"].between(0, 100).all()
    assert report["spearman_rho_median"] is not None
    assert report["spearman_rho_median"] > 0.5


def test_recommendations_emit_evidence() -> None:
    risk_df = pd.DataFrame(
        [
            {
                "community_board": "04 BRONX",
                "borough": "BRONX",
                "risk_score": 82.0,
                "ticket_count": 2000,
                "recent_growth_pct": 22.0,
                "open_backlog_pct": 14.0,
                "median_resolution_hours": 90.0,
                "top_complaint_type": "HEAT/HOT WATER",
                "top_issue_cluster": "Heat / Hot Water",
            }
        ]
    )
    recs = build_recommendations(
        risk_df,
        {
            "high_risk_threshold": 65.0,
            "moderate_risk_threshold": 45.0,
            "high_growth_pct": 15.0,
            "high_backlog_pct": 10.0,
            "slow_resolution_hours": 72.0,
        },
    )
    assert len(recs) == 1
    assert recs.loc[0, "priority"] == "Critical"
    assert "HPD" in recs.loc[0, "recommended_action"]
    assert "Surge" in recs.loc[0, "why_flagged"]


def test_forecast_metrics() -> None:
    m = compute_metrics(np.array([100, 100]), np.array([90, 110]))
    assert m["mae"] == 10.0
    assert m["rmse"] == 10.0
    assert m["wape_pct"] == 10.0
