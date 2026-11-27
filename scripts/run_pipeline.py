"""Run the complete AlphaForge Lite pipeline.

Workflow:
    download -> clean -> EDA -> features -> Random Forest -> backtest

Examples:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --symbols AAPL MSFT
    python scripts/run_pipeline.py --skip-download
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.eda import run_eda
from src.data.data_fetcher import get_stock_data
from src.data.data_processor import preprocess_stock
from src.data.feature_engineering import build_and_save_features
from src.models.train_model import train_model
from src.portfolio.backtester import run_backtest
from src.utils.config import START_DATE, STOCK_UNIVERSE

logger = logging.getLogger("alphaforge_lite")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download data, build features, train a model, and backtest."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=f"Stock symbols to process. Supported: {', '.join(STOCK_UNIVERSE)}",
    )
    parser.add_argument(
        "--start",
        default=START_DATE,
        help=f"First date to download (default: {START_DATE}).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use locally saved raw CSVs instead of downloading fresh data.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()
    symbols = [symbol.upper() for symbol in (args.symbols or STOCK_UNIVERSE)]

    unknown = [symbol for symbol in symbols if symbol not in STOCK_UNIVERSE]
    if unknown:
        raise SystemExit(
            f"Unsupported symbol(s): {', '.join(unknown)}. "
            f"Choose from: {', '.join(STOCK_UNIVERSE)}. "
            "Edit STOCK_UNIVERSE in src/utils/config.py to add more."
        )

    logger.info("Starting AlphaForge Lite pipeline for: %s", ", ".join(symbols))
    logger.info("Mode: %s", "cached raw data" if args.skip_download else "Yahoo Finance download")

    # Step 1: download and clean.
    cleaned_symbols: list[str] = []
    for symbol in symbols:
        try:
            get_stock_data(
                symbol,
                start=args.start,
                use_cache=args.skip_download,
            )
            preprocess_stock(symbol)
            cleaned_symbols.append(symbol)
        except Exception as exc:  # noqa: BLE001 - one bad symbol should not stop the run
            logger.error("Skipping %s during download/cleaning: %s", symbol, exc)

    if not cleaned_symbols:
        raise SystemExit(
            "No symbols could be prepared. Check your internet connection and try again."
        )

    # Step 2: exploratory data analysis.
    try:
        run_eda(cleaned_symbols)
    except Exception as exc:  # noqa: BLE001
        logger.error("EDA failed: %s", exc)

    # Step 3: feature engineering.
    featured_symbols: list[str] = []
    for symbol in cleaned_symbols:
        try:
            build_and_save_features(symbol)
            featured_symbols.append(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping features for %s: %s", symbol, exc)

    if not featured_symbols:
        raise SystemExit("No feature tables were created. See the errors above.")

    # Step 4: machine learning and step 5: backtesting.
    model_symbols: list[str] = []
    backtest_symbols: list[str] = []

    for symbol in featured_symbols:
        try:
            train_model(symbol)
            model_symbols.append(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping model for %s: %s", symbol, exc)

        try:
            run_backtest(symbol)
            backtest_symbols.append(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping backtest for %s: %s", symbol, exc)

    logger.info("Pipeline complete.")
    logger.info("Cleaned data: %s", ", ".join(cleaned_symbols))
    logger.info("Feature tables: %s", ", ".join(featured_symbols))
    logger.info("Models trained: %s", ", ".join(model_symbols) if model_symbols else "none")
    logger.info("Backtests: %s", ", ".join(backtest_symbols) if backtest_symbols else "none")
    logger.info("Start the dashboard with: streamlit run frontend/dashboard.py")


if __name__ == "__main__":
    main()
