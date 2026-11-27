"""Download historical stock data from Yahoo Finance with yfinance.

The raw data is saved as CSV under ``data/raw/stocks/``. If a download fails
(for example because the machine is offline), the function can fall back to a
previously downloaded CSV instead of crashing the whole pipeline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from src.utils.config import RAW_DATA_DIR, START_DATE

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _clean_downloaded_frame(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Turn a yfinance response into a simple Date-indexed OHLCV table."""
    if raw is None or raw.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for {symbol}. "
            "Check that the symbol is valid and try again later."
        )

    # A single-ticker download can still have MultiIndex columns, e.g.
    # ('Close', 'AAPL'). Keep the first level (the field name).
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise RuntimeError(
            f"Downloaded data for {symbol} is missing columns: {', '.join(missing)}."
        )

    frame = raw[REQUIRED_COLUMNS].copy()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame[frame.index.notna()]
    frame = frame.sort_index()
    frame = frame.dropna(how="all")
    frame.index.name = "Date"

    if frame.empty:
        raise RuntimeError(f"Downloaded data for {symbol} was empty after cleaning.")

    return frame


def download_stock_data(
    symbol: str,
    start: str = START_DATE,
    end: str | None = None,
    max_retries: int = 2,
) -> pd.DataFrame:
    """Download daily OHLCV data for one symbol.

    Parameters
    ----------
    symbol:
        Yahoo Finance ticker, for example ``"AAPL"``.
    start, end:
        Date strings passed to yfinance. ``end`` is optional.
    max_retries:
        Number of download attempts before giving up.

    Returns
    -------
    pandas.DataFrame
        Date-indexed OHLCV data.

    Raises
    ------
    RuntimeError
        If Yahoo Finance cannot be reached or returns no usable data.
    """
    import yfinance as yf

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s from Yahoo Finance (attempt %d/%d)", symbol, attempt, max_retries)
            raw = yf.download(
                symbol,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
            return _clean_downloaded_frame(raw, symbol)
        except Exception as exc:  # noqa: BLE001 - we retry and then report a friendly error
            last_error = exc
            logger.warning("Download attempt %d failed for %s: %s", attempt, symbol, exc)
            if attempt < max_retries:
                time.sleep(attempt)

    raise RuntimeError(
        f"Could not download data for {symbol} after {max_retries} attempts. "
        "Check your internet connection and try again."
    ) from last_error


def save_raw_data(
    data: pd.DataFrame,
    symbol: str,
    raw_dir: Path = RAW_DATA_DIR,
) -> Path:
    """Save raw OHLCV data to ``data/raw/stocks/<symbol>.csv``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{symbol.upper()}.csv"
    data.to_csv(path, index_label="Date")
    return path


def load_raw_data(symbol: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load a previously saved raw CSV.

    The loader also tolerates the older yfinance CSV layout that contains a
    second header row (a ticker name row) under the normal header.
    """
    path = raw_dir / f"{symbol.upper()}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No raw data found for {symbol} at {path}. "
            "Run the pipeline without --skip-download first."
        )

    frame = pd.read_csv(path)

    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame = frame.dropna(subset=["Date"]).set_index("Date")
    else:
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame[frame.index.notna()]

    frame.index.name = "Date"
    frame = frame.sort_index()
    return frame


def get_stock_data(
    symbol: str,
    start: str = START_DATE,
    end: str | None = None,
    use_cache: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Return data for one symbol, downloading it when needed.

    With ``use_cache=True`` the local CSV is used directly. Otherwise a fresh
    download is attempted and saved. If the download fails but a local CSV
    exists, that CSV is used as a fallback.
    """
    symbol = symbol.upper()

    if use_cache:
        logger.info("Using cached raw data for %s", symbol)
        return load_raw_data(symbol, raw_dir=raw_dir)

    try:
        data = download_stock_data(symbol, start=start, end=end)
        save_raw_data(data, symbol, raw_dir=raw_dir)
        logger.info("Saved %d rows of raw data for %s", len(data), symbol)
        return data
    except RuntimeError as exc:
        try:
            cached = load_raw_data(symbol, raw_dir=raw_dir)
        except FileNotFoundError:
            raise RuntimeError(
                f"Could not download {symbol} and no local file exists. "
                "Check your internet connection or add a CSV to data/raw/stocks/."
            ) from exc

        logger.warning("Download failed for %s. Using cached local data instead.", symbol)
        return cached
