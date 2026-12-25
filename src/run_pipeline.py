"""End-to-end reproducible pipeline runner for Community Issue Intelligence Engine."""

from __future__ import annotations

import argparse
import logging
import time

from src.forecast import run_forecast
from src.hotspots import run_hotspots
from src.ingest import run_ingest
from src.recommendations import run_recommendations
from src.scoring import run_scoring
from src.taxonomy import run_taxonomy

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CIIE analytics & ML pipeline.")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample", help="Use 100k sample or full 3.68M dataset.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    logger.info("=== Stage 1/6: Ingestion & Data Validation (mode=%s) ===", args.mode)
    run_ingest(mode=args.mode, config_path=args.config)

    logger.info("=== Stage 2/6: Semantic Issue Grouping & Full Merge ===")
    run_taxonomy(config_path=args.config)

    logger.info("=== Stage 3/6: Haversine Geospatial Hotspots ===")
    run_hotspots(config_path=args.config)

    logger.info("=== Stage 4/6: Risk Scoring & Sensitivity Analysis ===")
    run_scoring(config_path=args.config)

    logger.info("=== Stage 5/6: Backtested Weekly Forecasting ===")
    run_forecast(config_path=args.config)

    logger.info("=== Stage 6/6: Auditable Recommendations ===")
    run_recommendations(config_path=args.config)

    elapsed = time.perf_counter() - t0
    logger.info("=== Pipeline completed cleanly in %.1fs ===", elapsed)


if __name__ == "__main__":
    main()
