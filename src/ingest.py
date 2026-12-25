"""Data ingestion, validation, and Parquet export for NYC 311 requests."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Columns retained from NYC 311 raw CSVs (preserving keys, geography, and richer text).
RAW_COLUMN_MAP = {
    "Unique Key": "unique_key",
    "Created Date": "created_date",
    "Closed Date": "closed_date",
    "Agency": "agency",
    "Agency Name": "agency_name",
    "Problem (formerly Complaint Type)": "complaint_type",
    "Problem Detail (formerly Descriptor)": "descriptor",
    "Additional Details": "additional_details",
    "Resolution Description": "resolution_description",
    "Status": "status",
    "Location Type": "location_type",
    "Incident Zip": "zip_code",
    "City": "city",
    "Borough": "borough",
    "Community Board": "community_board",
    "Council District": "council_district",
    "Police Precinct": "police_precinct",
    "Open Data Channel Type": "channel",
    "Latitude": "latitude",
    "Longitude": "longitude",
}

# Fallback aliases for older NYC 311 exports.
ALT_COLUMN_MAP = {
    "Complaint Type": "complaint_type",
    "Descriptor": "descriptor",
}

_WS_RE = re.compile(r"\s+")
_SLASH_RE = re.compile(r"\s*/\s*")


def build_issue_text(
    complaint_type: Any,
    descriptor: Any,
    additional_details: Any = None,
    include_additional_details: bool = True,
) -> str:
    """Create a clean, non-stuttering natural text representation of a 311 ticket.

    Avoids redundant phrases like 'Graffiti Graffiti' or 'DOOR/WINDOW DOOR'
    while preserving natural casing/punctuation helpful for sentence embeddings.
    """
    ctype = "" if pd.isna(complaint_type) else str(complaint_type).strip()
    desc = "" if pd.isna(descriptor) else str(descriptor).strip()
    extra = "" if (not include_additional_details or pd.isna(additional_details)) else str(additional_details).strip()

    parts: list[str] = []
    if ctype:
        parts.append(_WS_RE.sub(" ", _SLASH_RE.sub(" / ", ctype)))

    if desc:
        desc_clean = _WS_RE.sub(" ", _SLASH_RE.sub(" / ", desc))
        ctype_tokens = set(re.findall(r"[a-z0-9]+", ctype.lower()))
        desc_tokens = re.findall(r"[a-z0-9]+", desc_clean.lower())
        # Append descriptor only if it adds information not already identical to complaint_type.
        if desc_tokens and not (set(desc_tokens).issubset(ctype_tokens)):
            parts.append(desc_clean)

    if extra:
        extra_clean = _WS_RE.sub(" ", extra)
        if extra_clean.lower() not in {"unspecified", "n/a", "none", "unknown"}:
            parts.append(extra_clean[:120])

    return " — ".join(parts) if parts else "Unknown Issue"


def _normalize_chunk(df: pd.DataFrame, cfg: dict[str, Any], stats: dict[str, int]) -> pd.DataFrame:
    """Rename, parse, validate, and enrich a single dataframe chunk."""
    rename = {k: v for k, v in RAW_COLUMN_MAP.items() if k in df.columns}
    for k, v in ALT_COLUMN_MAP.items():
        if k in df.columns and v not in rename.values():
            rename[k] = v
    df = df.rename(columns=rename)
    keep_cols = [c for c in RAW_COLUMN_MAP.values() if c in df.columns]
    df = df[keep_cols].copy()

    stats["rows_read"] += len(df)

    # Deduplicate on Unique Key inside chunk (global dedup runs after concat).
    if "unique_key" in df.columns:
        df["unique_key"] = pd.to_numeric(df["unique_key"], errors="coerce").astype("Int64")

    # Parse timestamps reliably with mixed format support.
    df["created_date"] = pd.to_datetime(df["created_date"], format="mixed", errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], format="mixed", errors="coerce")

    bad_created = int(df["created_date"].isna().sum())
    stats["dropped_bad_created_date"] += bad_created
    df = df[df["created_date"].notna()].copy()

    # Filter to complete calendar months (drops partial December tail!).
    start_dt = pd.Timestamp(cfg["ingest"]["start_date"])
    end_dt = pd.Timestamp(cfg["ingest"]["end_date_exclusive"])
    in_window = (df["created_date"] >= start_dt) & (df["created_date"] < end_dt)
    stats["dropped_outside_date_window"] += int((~in_window).sum())
    df = df[in_window].copy()

    # Clean geographic fields & validate NYC bounding box.
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    bbox = cfg["ingest"]["nyc_bbox"]
    valid_coords = (
        df["latitude"].between(bbox["lat_min"], bbox["lat_max"])
        & df["longitude"].between(bbox["lon_min"], bbox["lon_max"])
    )
    df["has_valid_coords"] = valid_coords.fillna(False)
    stats["invalid_or_missing_coords"] += int((~df["has_valid_coords"]).sum())
    df.loc[~df["has_valid_coords"], ["latitude", "longitude"]] = np.nan

    # Normalize ZIP codes as 5-digit strings where valid.
    if "zip_code" in df.columns:
        zip_num = pd.to_numeric(df["zip_code"], errors="coerce")
        valid_zip = zip_num.between(10000, 11699)
        df["zip_code"] = np.where(valid_zip, zip_num.fillna(-1).astype(int).astype(str), pd.NA)
        df["zip_code"] = df["zip_code"].astype("string")

    # Standardize categorical text fields.
    for col in ("agency", "agency_name", "complaint_type", "descriptor", "status", "borough", "community_board", "channel"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "borough" in df.columns:
        df["borough"] = df["borough"].replace({"": pd.NA, "Unspecified": pd.NA})
    if "community_board" in df.columns:
        df["community_board"] = df["community_board"].replace({"": pd.NA, "Unspecified": pd.NA})
        df["community_board"] = df["community_board"].mask(
            df["community_board"].str.startswith("0 Unspecified", na=False), pd.NA
        )

    # Resolution duration in FLOAT HOURS (fixes .dt.days zero-truncation bug).
    raw_hours = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 3600.0
    max_hours = float(cfg["ingest"]["max_valid_resolution_days"]) * 24.0
    neg_mask = raw_hours < 0
    extreme_mask = raw_hours > max_hours
    stats["flagged_negative_resolution"] += int(neg_mask.sum())
    stats["flagged_extreme_resolution"] += int(extreme_mask.sum())

    valid_res = raw_hours.notna() & (~neg_mask) & (~extreme_mask)
    df["resolution_hours"] = np.where(valid_res, raw_hours, np.nan).astype("float32")
    df["is_open"] = df["status"].str.lower().isin({"open", "in progress", "assigned", "pending", "started"}).fillna(False)

    # Time features useful for downstream EDA, scoring, and forecasting.
    df["created_month"] = df["created_date"].dt.to_period("M").astype(str)
    df["created_week"] = df["created_date"].dt.to_period("W-MON").dt.start_time

    # Build clean structured text template (preserves ALL rows!).
    include_extra = bool(cfg["taxonomy"].get("include_additional_details", True))
    df["issue_template"] = [
        build_issue_text(ct, desc, None, include_additional_details=False)
        for ct, desc in zip(df["complaint_type"], df["descriptor"])
    ]
    if include_extra and "additional_details" in df.columns:
        df["issue_text"] = [
            build_issue_text(ct, desc, ad, include_additional_details=True)
            for ct, desc, ad in zip(df["complaint_type"], df["descriptor"], df["additional_details"])
        ]
    else:
        df["issue_text"] = df["issue_template"]

    return df


def run_ingest(mode: str = "sample", config_path: str | Path | None = None) -> dict[str, Any]:
    """Run ingestion pipeline and write clean Parquet dataset + quality report."""
    cfg = load_config(config_path)
    raw_path: Path = cfg["paths"]["full_raw_csv"] if mode == "full" else cfg["paths"]["sample_raw_csv"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    stats = {
        "rows_read": 0,
        "dropped_bad_created_date": 0,
        "dropped_outside_date_window": 0,
        "dropped_duplicate_unique_key": 0,
        "invalid_or_missing_coords": 0,
        "flagged_negative_resolution": 0,
        "flagged_extreme_resolution": 0,
    }

    # Only load columns we actually map (saves massive RAM on 3.68M rows).
    wanted_raw = set(RAW_COLUMN_MAP.keys()) | set(ALT_COLUMN_MAP.keys())
    header_cols = pd.read_csv(raw_path, nrows=0).columns.tolist()
    usecols = [c for c in header_cols if c in wanted_raw]

    logger.info("Ingesting %s (mode=%s, %d/%d columns)...", raw_path.name, mode, len(usecols), len(header_cols))
    chunk_size = int(cfg["ingest"].get("chunk_size", 200000))
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(raw_path, usecols=usecols, chunksize=chunk_size, low_memory=False):
        chunks.append(_normalize_chunk(chunk, cfg, stats))

    df = pd.concat(chunks, ignore_index=True)

    # Global deduplication strictly on Unique Key (never on complaint text!).
    before_dedup = len(df)
    if "unique_key" in df.columns:
        df = df.drop_duplicates(subset=["unique_key"], keep="first")
    else:
        df = df.drop_duplicates()
    stats["dropped_duplicate_unique_key"] = before_dedup - len(df)

    # Optimize string/categorical storage for fast Parquet I/O.
    for col in ("agency", "agency_name", "status", "borough", "channel", "created_month"):
        if col in df.columns:
            df[col] = df[col].astype("category")

    out_path = cfg["paths"]["processed_dir"] / "ciie_clean.parquet"
    df.to_parquet(out_path, index=False)

    res_valid = df["resolution_hours"].dropna()
    report = {
        "mode": mode,
        "source_file": raw_path.name,
        "output_file": str(out_path.relative_to(cfg["paths"]["processed_dir"].parents[1])),
        "rows_final": int(len(df)),
        "unique_complaint_types": int(df["complaint_type"].nunique()),
        "unique_issue_templates": int(df["issue_template"].nunique()),
        "unique_issue_texts": int(df["issue_text"].nunique()),
        "date_min": str(df["created_date"].min()),
        "date_max": str(df["created_date"].max()),
        "months_covered": int(df["created_month"].nunique()),
        "valid_coords_pct": round(float(df["has_valid_coords"].mean() * 100), 2),
        "open_tickets_pct": round(float(df["is_open"].mean() * 100), 2),
        "median_resolution_hours": round(float(res_valid.median()), 2) if len(res_valid) else None,
        "p90_resolution_hours": round(float(res_valid.quantile(0.90)), 2) if len(res_valid) else None,
        "null_rates_pct": {
            col: round(float(df[col].isna().mean() * 100), 2)
            for col in ("closed_date", "descriptor", "borough", "community_board", "zip_code", "latitude")
            if col in df.columns
        },
        **stats,
    }

    report_path = cfg["paths"]["artifacts_dir"] / "ingest_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved %d clean rows -> %s", len(df), out_path)
    logger.info("Ingest summary: %s", json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and clean NYC 311 data into Parquet.")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    run_ingest(mode=args.mode, config_path=args.config)


if __name__ == "__main__":
    main()
