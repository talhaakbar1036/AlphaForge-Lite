"""Clean downloaded stock data and save it for analysis.

Cleaning steps:
1. Make sure the Date index is a real datetime index.
2. Remove duplicate dates and sort oldest to newest.
3. Convert OHLCV columns to numbers.
4. Fill very small gaps (up to five rows) and drop rows without a Close price.
5. Validate that all required columns are present.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.data.data_fetcher import load_raw_data
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def validate_required_columns(data: pd.DataFrame, symbol: str = "?") -> None:
    """Raise a clear error when required OHLCV columns are missing."""
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            f"{symbol}: missing required columns: {', '.join(missing)}. "
            f"Expected these columns: {', '.join(REQUIRED_COLUMNS)}."
        )


def clean_price_data(data: pd.DataFrame, symbol: str = "?") -> pd.DataFrame:
    """Return a clean, chronologically sorted OHLCV DataFrame."""
    frame = data.copy()

    # Accept either a Date column or a DatetimeIndex.
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame = frame.dropna(subset=["Date"]).set_index("Date")
    else:
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame[frame.index.notna()]

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(
            f"{symbol}: data needs a Date column or a DatetimeIndex."
        )

    frame.index.name = "Date"

    # If yfinance supplied only an adjusted close, use it as Close.
    if "Close" not in frame.columns and "Adj Close" in frame.columns:
        frame["Close"] = frame["Adj Close"]

    validate_required_columns(frame, symbol)

    frame = frame.loc[:, ~frame.columns.duplicated()]
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]

    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(how="all", subset=REQUIRED_COLUMNS)
    frame[REQUIRED_COLUMNS] = frame[REQUIRED_COLUMNS].ffill(limit=5)
    frame = frame.dropna(subset=REQUIRED_COLUMNS)
    frame["Volume"] = frame["Volume"].clip(lower=0)

    return frame[REQUIRED_COLUMNS]


def save_clean_data(
    data: pd.DataFrame,
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Save cleaned OHLCV data to ``data/processed/<symbol>_clean.csv``."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / f"{symbol.upper()}_clean.csv"
    data.to_csv(path, index_label="Date")
    return path


def load_clean_data(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load a cleaned CSV, raising a friendly error when it is missing."""
    path = processed_dir / f"{symbol.upper()}_clean.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned data not found for {symbol} at {path}. "
            "Run `python scripts/run_pipeline.py` first."
        )

    frame = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    frame.index.name = "Date"
    return frame.sort_index()


def preprocess_stock(
    symbol: str,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load raw data, clean it, save it, and return the cleaned frame."""
    raw = load_raw_data(symbol, raw_dir=raw_dir)
    cleaned = clean_price_data(raw, symbol)
    save_clean_data(cleaned, symbol, processed_dir=processed_dir)
    logger.info("Cleaned %s: %d rows", symbol.upper(), len(cleaned))
    return cleaned
