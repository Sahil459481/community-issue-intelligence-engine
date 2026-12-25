"""Interactive Streamlit Dashboard for Community Issue Intelligence Engine.

Reads ONLY precomputed Parquet/JSON artifacts produced by `python -m src.run_pipeline`.
Never retrains models or reloads multi-gigabyte raw CSVs on page load.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

st.set_page_config(
    page_title="Community Issue Intelligence Engine",
    page_icon="🏙️",
    layout="wide",
)


@st.cache_data
def load_json(name: str) -> dict:
    path = ARTIFACTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def load_parquet(name: str) -> pd.DataFrame:
    path = ARTIFACTS_DIR / name
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _check_artifacts() -> bool:
    required = [
        "ingest_report.json",
        "taxonomy_metrics.json",
        "cluster_summary.parquet",
        "hotspots.parquet",
        "risk_scores.parquet",
        "forecast_report.json",
        "recommendations.parquet",
    ]
    missing = [f for f in required if not (ARTIFACTS_DIR / f).exists()]
    if missing:
        st.error(
            "Pipeline artifacts are missing: "
            + ", ".join(missing)
            + "\n\nRun: `python -m src.run_pipeline --mode sample`"
        )
        return False
    return True


def main() -> None:
    st.title("🏙️ Community Issue Intelligence Engine")
    st.caption(
        "Civic analytics and honest applied NLP on NYC 311 service requests — "
        "full ticket preservation, baseline-benchmarked models, and auditable recommendations."
    )

    if not _check_artifacts():
        st.stop()

    ingest = load_json("ingest_report.json")
    tax_metrics = load_json("taxonomy_metrics.json")
    hs_report = load_json("hotspots_report.json")
    score_report = load_json("scoring_report.json")
    fc_report = load_json("forecast_report.json")

    cluster_summary = load_parquet("cluster_summary.parquet")
    template_map = load_parquet("template_map.parquet")
    hotspots = load_parquet("hotspots.parquet")
    grid = load_parquet("spatial_grid.parquet")
    risk_df = load_parquet("risk_scores.parquet")
    weekly = load_parquet("weekly_history.parquet")
    backtest = load_parquet("forecast_backtest.parquet")
    future_fc = load_parquet("forecast_future.parquet")
    cluster_weekly = load_parquet("cluster_weekly.parquet")
    recs = load_parquet("recommendations.parquet")

    # Sidebar filters
    st.sidebar.header("Filters")
    boroughs = sorted([b for b in risk_df["borough"].dropna().unique().tolist() if b != "Unknown"])
    selected_boroughs = st.sidebar.multiselect("Borough", boroughs, default=boroughs)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pipeline Snapshot**")
    st.sidebar.write(f"- Mode: `{ingest.get('mode', 'sample')}`")
    st.sidebar.write(f"- Tickets preserved: **{ingest.get('rows_final', 0):,}**")
    st.sidebar.write(f"- Window: `{ingest.get('date_min', '')[:10]}` → `{ingest.get('date_max', '')[:10]}`")
    st.sidebar.write(f"- Negative res. flagged: **{ingest.get('flagged_negative_resolution', 0):,}**")

    tabs = st.tabs([
        "Overview",
        "Issue Taxonomy (NLP)",
        "Geospatial Hotspots",
        "Risk & Sensitivity",
        "Forecasts (Backtested)",
        "Action Recommendations",
    ])

    # --- TAB 1: Overview ---
    with tabs[0]:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Clean Tickets", f"{ingest['rows_final']:,}")
        c2.metric("Rows Preserved", f"{tax_metrics['rows_preserved_pct']}%")
        c3.metric("Issue Groups", f"{tax_metrics['selected_metrics']['n_clusters']}")
        c4.metric("Median Resolution", f"{ingest['median_resolution_hours']} h")
        c5.metric("Open Backlog", f"{ingest['open_tickets_pct']}%")

        st.subheader("Top Discovered Macro-Issue Groups (Weighted by Actual Ticket Volume)")
        fig_bar = px.bar(
            cluster_summary.sort_values("ticket_count", ascending=True),
            x="ticket_count",
            y="cluster_label",
            color="top_agency",
            orientation="h",
            hover_data=["share_pct", "top_complaint_type", "median_resolution_hours", "open_rate_pct"],
            labels={"ticket_count": "Tickets", "cluster_label": "Issue Group", "top_agency": "Top Agency"},
        )
        fig_bar.update_layout(height=520, yaxis_title="")
        st.plotly_chart(fig_bar, use_container_width=True)

        with st.expander("Data Quality & Scope Notes"):
            st.json(ingest)

    # --- TAB 2: NLP Issue Taxonomy ---
    with tabs[1]:
        st.subheader("Semantic Issue Grouping — Raw-Space Model Benchmark")
        st.info(
            "Unique `(complaint_type, descriptor)` templates are deduplicated **only** for embedding speed, "
            "evaluated on **raw cosine space** (never UMAP-compressed 10D space!), and **merged back onto all tickets**."
        )

        bench_df = pd.DataFrame(tax_metrics["benchmarks"])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
        st.caption(f"Selected model: **{tax_metrics['selected_model']}**")

        if not template_map.empty:
            st.subheader("Template Embedding Map (2D UMAP — Visualization Only)")
            fig_umap = px.scatter(
                template_map,
                x="umap_x",
                y="umap_y",
                color="cluster_label",
                size="ticket_count",
                size_max=40,
                hover_data=["issue_template", "dominant_agency", "ticket_count", "median_resolution_hours"],
                labels={"umap_x": "UMAP 1", "umap_y": "UMAP 2", "cluster_label": "Issue Group"},
            )
            fig_umap.update_layout(height=540)
            st.plotly_chart(fig_umap, use_container_width=True)

        st.subheader("Cluster Summary Table")
        st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

    # --- TAB 3: Geospatial Hotspots ---
    with tabs[2]:
        st.subheader("Haversine DBSCAN Hotspots & Full-Coverage Grid Density")
        m1, m2, m3 = st.columns(3)
        m1.metric("Hotspots Found", hs_report.get("hotspots_found", 0))
        m2.metric("Radius (eps)", f"{hs_report.get('eps_km', 0)} km")
        m3.metric("Tickets in Hotspots", f"{hs_report.get('hotspot_ticket_share_pct', 0)}%")

        hs_filt = hotspots[hotspots["borough"].isin(selected_boroughs)] if not hotspots.empty else hotspots
        if not hs_filt.empty:
            fig_map = px.scatter_map(
                hs_filt.head(200),
                lat="latitude",
                lon="longitude",
                size="estimated_full_tickets",
                color="open_rate_pct",
                hover_name="community_board",
                hover_data=["borough", "top_issue_cluster", "top_complaint_type", "estimated_full_tickets", "median_resolution_hours"],
                color_continuous_scale="YlOrRd",
                zoom=9.8,
                center={"lat": 40.7128, "lon": -73.95},
                height=520,
                map_style="open-street-map",
            )
            st.plotly_chart(fig_map, use_container_width=True)
            st.dataframe(hs_filt.head(50), use_container_width=True, hide_index=True)
        elif not grid.empty:
            st.info("No dense DBSCAN clusters met the current threshold; showing spatial grid density.")
            st.dataframe(grid.head(50), use_container_width=True, hide_index=True)

    # --- TAB 4: Risk & Sensitivity ---
    with tabs[3]:
        st.subheader("Community Board Risk Score (0–100)")
        st.warning(score_report.get("caveat", ""))

        r1, r2, r3 = st.columns(3)
        r1.metric("Boards Scored", score_report.get("community_boards_scored", 0))
        r2.metric("Median Spearman ρ", f"{score_report.get('spearman_rho_median', 'N/A')}")
        r3.metric("Top-10 Overlap (200 trials)", f"{round((score_report.get('top10_overlap_mean') or 0)*100, 1)}%")

        rf = risk_df[risk_df["borough"].isin(selected_boroughs)]
        fig_risk = px.bar(
            rf.head(25).sort_values("risk_score", ascending=True),
            x="risk_score",
            y="community_board",
            color="risk_tier",
            orientation="h",
            color_discrete_map={"High": "#d62728", "Moderate": "#ff7f0e", "Low": "#2ca02c"},
            hover_data=["borough", "ticket_count", "recent_growth_pct", "open_backlog_pct", "median_resolution_hours", "top_issue_cluster"],
            height=560,
        )
        fig_risk.update_layout(yaxis_title="", xaxis_title="Risk Score (0–100)")
        st.plotly_chart(fig_risk, use_container_width=True)

        st.dataframe(
            rf[[
                "risk_rank", "community_board", "borough", "risk_score", "risk_tier",
                "ticket_count", "recent_growth_pct", "open_backlog_pct",
                "median_resolution_hours", "top_issue_cluster",
            ]],
            use_container_width=True,
            hide_index=True,
        )

    # --- TAB 5: Forecasts ---
    with tabs[4]:
        st.subheader("Weekly Complaint Volume Forecast (Chronological Holdout)")
        st.info(fc_report.get("caveat", ""))

        st.markdown("**Holdout Model Leaderboard (lower WAPE / MAE is better)**")
        st.dataframe(pd.DataFrame(fc_report["leaderboard"]), use_container_width=True, hide_index=True)

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=weekly["week_start"], y=weekly["ticket_count"], mode="lines+markers", name="Actual Weekly"))
        fig_fc.add_trace(go.Scatter(
            x=backtest["week_start"], y=backtest["predicted_tickets"],
            mode="lines+markers", name=f"Backtest ({fc_report['selected_model']})", line=dict(dash="dash"),
        ))
        fig_fc.add_trace(go.Scatter(
            x=future_fc["week_start"], y=future_fc["forecast_tickets"],
            mode="lines+markers", name="Forward Forecast", line=dict(color="#d62728"),
        ))
        fig_fc.add_trace(go.Scatter(
            x=pd.concat([future_fc["week_start"], future_fc["week_start"][::-1]]),
            y=pd.concat([future_fc["upper_90"], future_fc["lower_90"][::-1]]),
            fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip", name="90% Interval",
        ))
        fig_fc.update_layout(height=460, xaxis_title="Week Start", yaxis_title="Complaints / Week")
        st.plotly_chart(fig_fc, use_container_width=True)

        if not cluster_weekly.empty:
            st.subheader("Weekly Trend by Top 5 Issue Groups")
            fig_cw = px.line(cluster_weekly, x="week_start", y="ticket_count", color="cluster_label", height=380)
            st.plotly_chart(fig_cw, use_container_width=True)

    # --- TAB 6: Recommendations ---
    with tabs[5]:
        st.subheader("Auditable Municipal Action Recommendations")
        rec_f = recs[recs["borough"].isin(selected_boroughs)] if not recs.empty else recs
        priorities = st.multiselect("Priority", ["Critical", "High", "Monitor"], default=["Critical", "High", "Monitor"])
        if not rec_f.empty:
            rec_f = rec_f[rec_f["priority"].isin(priorities)]
            st.metric("Flagged Community Boards", len(rec_f))
            st.dataframe(rec_f, use_container_width=True, hide_index=True)
        else:
            st.info("No recommendations match the current filter.")


if __name__ == "__main__":
    main()
