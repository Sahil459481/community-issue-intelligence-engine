"""Auditable rule-based municipal action recommendation engine."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _pick_action(complaint_type: str, issue_cluster: str) -> str:
    """Map dominant issue type/cluster to concrete operational intervention."""
    text = f"{complaint_type} {issue_cluster}".lower()
    if any(k in text for k in ("heat", "hot water", "plumbing", "paint", "door", "unsanitary", "mold", "pest")):
        return "Schedule targeted HPD building inspections and landlord compliance follow-ups"
    if any(k in text for k in ("illegal parking", "blocked driveway", "double parked", "abandoned vehicle")):
        return "Deploy peak-hour NYPD traffic enforcement sweeps and review curb signage"
    if any(k in text for k in ("noise", "loud music", "banging", "party")):
        return "Target late-evening noise patrols and community mediation outreach"
    if any(k in text for k in ("street condition", "pothole", "sidewalk", "traffic signal", "street light")):
        return "Dispatch DOT road repair / signal maintenance crew"
    if any(k in text for k in ("water", "sewer", "catch basin", "leak", "hydrant")):
        return "Inspect water/sewer mains and clear storm catch basins"
    if any(k in text for k in ("dirty", "garbage", "dumping", "sanitation", "rodent", "trash")):
        return "Increase sanitation pickup cadence and containerization checks"
    if any(k in text for k in ("tree", "park")):
        return "Prioritize Parks forestry inspection and hazard pruning"
    return "Conduct focused multi-agency root-cause audit for this Community Board"


def build_recommendations(risk_df: pd.DataFrame, rcfg: dict[str, Any]) -> pd.DataFrame:
    """Generate explainable, evidence-backed recommendations per flagged Community Board."""
    high_risk = float(rcfg["high_risk_threshold"])
    mod_risk = float(rcfg["moderate_risk_threshold"])
    high_growth = float(rcfg["high_growth_pct"])
    high_backlog = float(rcfg["high_backlog_pct"])
    slow_res = float(rcfg["slow_resolution_hours"])

    rows: list[dict[str, Any]] = []
    for _, r in risk_df.iterrows():
        triggers: list[str] = []
        if r["risk_score"] >= high_risk:
            triggers.append(f"High risk score ({r['risk_score']:.1f}/100)")
        elif r["risk_score"] >= mod_risk:
            triggers.append(f"Moderate risk score ({r['risk_score']:.1f}/100)")

        if r["recent_growth_pct"] >= high_growth:
            triggers.append(f"Surge of +{r['recent_growth_pct']:.1f}% vs prior 60d")
        if r["open_backlog_pct"] >= high_backlog:
            triggers.append(f"Elevated open backlog ({r['open_backlog_pct']:.1f}%)")
        if pd.notna(r["median_resolution_hours"]) and r["median_resolution_hours"] >= slow_res:
            triggers.append(f"Slow median resolution ({r['median_resolution_hours']:.1f}h)")

        if not triggers:
            continue

        priority = "Critical" if (r["risk_score"] >= high_risk and len(triggers) >= 2) else (
            "High" if r["risk_score"] >= high_risk or r["recent_growth_pct"] >= high_growth else "Monitor"
        )
        rows.append(
            {
                "priority": priority,
                "community_board": r["community_board"],
                "borough": r["borough"],
                "risk_score": float(r["risk_score"]),
                "ticket_count": int(r["ticket_count"]),
                "recent_growth_pct": float(r["recent_growth_pct"]),
                "open_backlog_pct": float(r["open_backlog_pct"]),
                "median_resolution_hours": round(float(r["median_resolution_hours"]), 1)
                if pd.notna(r["median_resolution_hours"])
                else None,
                "dominant_issue": r["top_complaint_type"],
                "issue_cluster": r["top_issue_cluster"],
                "recommended_action": _pick_action(str(r["top_complaint_type"]), str(r["top_issue_cluster"])),
                "why_flagged": " | ".join(triggers),
            }
        )

    rec_df = pd.DataFrame(rows)
    if len(rec_df):
        order = {"Critical": 0, "High": 1, "Monitor": 2}
        rec_df["_ord"] = rec_df["priority"].map(order).fillna(3)
        rec_df = rec_df.sort_values(["_ord", "risk_score"], ascending=[True, False]).drop(columns=["_ord"]).reset_index(drop=True)
    return rec_df


def run_recommendations(config_path: str | Path | None = None) -> int:
    """Load risk scores and generate recommendations Parquet artifact."""
    cfg = load_config(config_path)
    artifacts_dir: Path = cfg["paths"]["artifacts_dir"]
    risk_df = pd.read_parquet(artifacts_dir / "risk_scores.parquet")
    rec_df = build_recommendations(risk_df, cfg["recommendations"])
    out_path = artifacts_dir / "recommendations.parquet"
    rec_df.to_parquet(out_path, index=False)
    logger.info("Generated %d auditable recommendations -> %s", len(rec_df), out_path)
    return len(rec_df)


if __name__ == "__main__":
    run_recommendations()
