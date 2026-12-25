# Community Issue Intelligence Engine

A reproducible civic analytics and applied NLP pipeline built on **NYC 311 Service Requests** (2026).

This project cleans and validates raw 311 records into Parquet, groups structured complaint templates into macro-issue clusters using sentence embeddings (benchmarked honestly against a TF-IDF baseline on raw cosine space and merged back onto **100% of tickets**), detects geospatial hotspots with Haversine DBSCAN, computes sensitivity-tested Community Board risk scores, backtests weekly forecasts against simple baselines, and surfaces auditable action recommendations in a Streamlit dashboard.

> **Honest Scope Note:** NYC 311's `Problem` / `Problem Detail` fields are structured dropdown categories, not free-form citizen essays. Sentence embeddings are used here to group those templates into a compact macro-taxonomy (deduplicated strictly for encoding speed, then merged back to all rows). All limitations and model failures (such as a naive baseline beating ETS on 11 months of weekly data) are reported transparently below.

---

## Architecture

```text
Community Issue Intelligence Engine/
├── configs/default.yaml         # Single source of truth for paths, windows & hyperparameters
├── src/
│   ├── config.py                # Portable pathlib-based path resolution (zero hardcoded paths)
│   ├── ingest.py                # Chunked CSV -> clean Parquet (Unique Key dedup, Jan–Nov window, NYC bbox, float hours)
│   ├── taxonomy.py              # MiniLM embeddings, raw-cosine model benchmark, c-TF-IDF labels, full back-merge
│   ├── hotspots.py              # Haversine DBSCAN on radian coordinates + full-coverage spatial grid
│   ├── scoring.py               # 0–100 Community Board Risk Score + 200-trial Dirichlet sensitivity check
│   ├── forecast.py              # Weekly complete-week holdout benchmark (Naive, MA-4, Drift, Damped ETS)
│   ├── recommendations.py       # Auditable action rules with explicit "why flagged" evidence strings
│   └── run_pipeline.py          # Single CLI entry point (--mode sample | --mode full)
├── app/streamlit_app.py         # Interactive dashboard reading precomputed artifacts only
├── notebooks/01_overview.ipynb  # Thin exploratory notebook consuming artifacts
├── tests/test_pipeline.py       # Unit tests for text cleaning, hotspots, scoring, recs, metrics
├── requirements.txt
└── LICENSE
```

Raw CSVs (`data/`), local embedding caches (`artifacts/*.npy`), and intermediate cleaned datasets are gitignored. Lightweight precomputed dashboard artifacts (`artifacts/*.json` and `artifacts/*.parquet`, ~402 KB total) are committed so the live Streamlit dashboard loads immediately without raw multi-GB CSVs.

---

## Quickstart

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Place NYC 311 raw CSV under data/raw/ (or 100k sample under data/processed/)
#    Paths can be customized in configs/default.yaml

# 3. Run the full 6-stage pipeline
python -m src.run_pipeline --mode sample   # 100k sample (~55s on CPU)
# python -m src.run_pipeline --mode full   # full 3.68M-row file

# 4. Run unit tests
python -m pytest -v

# 5. Launch the interactive dashboard
streamlit run app/streamlit_app.py
```

---

## Measured Results (100k Sample Run)

### 1. Data Quality & Ingestion (`src/ingest.py`)
- **Rows read:** `100,000`
- **Rows retained:** **`99,641`** (truncated `359` partial rows from Dec 1–2, 2026 so incomplete month tails cannot distort trends)
- **Date window:** `2026-01-01` → `2026-11-30` (11 complete calendar months)
- **Negative resolution durations flagged & excluded from SLA stats:** **`41`** (previously silently included as `-42` days)
- **Valid NYC coordinates:** `97.78%` (`2,211` missing/out-of-bounds excluded from mapping)
- **Median resolution time:** **`7.39 hours`** (90th percentile: `374.75 hours`; open backlog: `5.81%`)

### 2. Semantic Issue Grouping (`src/taxonomy.py`)
Unique `(complaint_type, descriptor)` templates (`887`) are deduplicated **only for encoding speed**, clustered, and **merged back onto all `99,641` rows** (`100.0%` row preservation, `0%` dropped tickets). Evaluation is computed on **raw embedding cosine space**—never on UMAP-compressed coordinates.

| Model | Clusters | Min Tickets | Max Share | Ticket Noise | Silhouette (Raw Cosine) | Weighted Agency Purity |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + KMeans (k=14 baseline) | 14 | — | — | 0.0% | `0.0773` | `0.6963` |
| **MiniLM + Spherical KMeans (k=22) ✓** | **22** | **54** | **19.54%** | **0.0%** | **`0.2132`** | **`0.7595`** |
| MiniLM + Agglomerative Cosine (k=22) | 22 | 1 | 34.02% | 0.0% | `0.1492` | `0.7551` |
| MiniLM + UMAP10 + HDBSCAN (raw 384D eval) | 21 | — | — | 4.51% | `0.1962` | `0.7749` |

*(Selected model balances raw cosine silhouette, weighted agency purity, and cluster balance—penalizing singleton tails and giant catch-all blobs.)*

### 3. Geospatial Hotspots (`src/hotspots.py`)
- **Algorithm:** Haversine DBSCAN on radian coordinates (`eps = 0.35 km`, `min_samples = 40`, capped sample of `35,000` valid points for laptop speed)
- **Result:** **`50` dense hotspots** capturing **`67.98%`** of sampled tickets
- **Full-coverage grid:** **`31,314`** lat/lon cells aggregated from all `97,430` valid-coordinate tickets

### 4. Community Board Risk Score (`src/scoring.py`)
- **64** Community Boards scored (`12` low-volume boards with `< 100` tickets excluded)
- **Formula (robust 5th–95th percentile scaling):** `0.30 × volume_per_day + 0.25 × recent_growth + 0.25 × median_resolution_hours + 0.20 × open_backlog_rate`
- **Sensitivity analysis (200 Dirichlet-perturbed weight trials):** median Spearman `ρ = 0.9521` (5th percentile `0.8498`), mean top-10 overlap **`84.7%`**
- **Caveat:** Not normalized by residential population; dense/commercial districts naturally rank higher on raw volume.

### 5. Weekly Forecasting Backtest (`src/forecast.py`)
Strictly complete 7-day Monday-start weeks (`47` total: `39` train / `8` out-of-time holdout weeks).

| Model | Holdout MAE | Holdout RMSE | Holdout WAPE |
|---|---:|---:|---:|
| **Naive (Last Week) ✓** | **`106.12`** | `130.36` | **`5.01%`** |
| Moving Average (4-wk) | `111.31` | **`125.03`** | `5.26%` |
| Linear Drift | `119.34` | `147.61` | `5.64%` |
| ETS (Damped Trend) | `121.65` | `143.88` | `5.75%` |

Because the dataset covers only 11 months (< 2 annual cycles), **yearly seasonality cannot be learned reliably**; the pipeline keeps the simple baseline that actually wins on holdout error instead of forcing Prophet blindly.

### 6. Auditable Recommendations (`src/recommendations.py`)
Generated **`34`** prioritized interventions (Critical / High / Monitor), each tied to explicit numeric triggers in `why_flagged` (risk score, 60-day surge %, open backlog %, median resolution hours) and mapped to domain-specific agency actions.

---

## Known Limitations & Next Improvements
- **Structured short labels limit NLP ceiling:** Some clusters still show minor semantic spillover (e.g., `Abandoned Vehicle` grouped with property/elevator labels in the 22-cluster spherical KMeans solution). Pairing this engine with genuine free-text civic complaints (e.g., SeeClickFix, CFPB, or city subreddit reports) is the highest-impact ML upgrade.
- **No per-capita normalization yet:** Joining NYC Census / NTA population data would let the risk score distinguish truly underserved neighborhoods from high-foot-traffic hubs.
- **Single-year forecasting history:** Pulling 3+ years from the NYC Open Data Socrata API enables true seasonal forecasting (SARIMA / Prophet / LightGBM with lag + weather features).
