"""Create simple technical indicators and the next-day direction target.

Feature rules:
* Every feature on day *t* uses data available up to day *t*'s close.
* The target uses day *t+1*'s close, so it is shifted by one day.
* The last row therefore has no target and is dropped before model training.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data_processor import load_clean_data
from src.utils.config import PROCESSED_DATA_DIR, TARGET_COLUMN

logger = logging.getLogger(__name__)


def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Wilder's Relative Strength Index (RSI).

    RSI is between 0 and 100. Values above 70 are often described as
    "overbought" and values below 30 as "oversold".
    """
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    average_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    average_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))

    # If there were no losses, RSI is 100. If there was no movement at all,
    # a neutral value of 50 is more useful than a missing value.
    rsi = rsi.where(average_loss != 0, 100.0)
    rsi = rsi.where(~((average_gain == 0) & (average_loss == 0)), 50.0)
    return rsi


def calculate_macd(
    close: pd.Series,
    fast_window: int = 12,
    slow_window: int = 26,
    signal_window: int = 9,
) -> pd.DataFrame:
    """Calculate the MACD line, signal line, and histogram."""
    fast_ema = close.ewm(span=fast_window, adjust=False).mean()
    slow_ema = close.ewm(span=slow_window, adjust=False).mean()

    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_window, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": histogram,
        },
        index=close.index,
    )


def add_technical_indicators(price_data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the price data with the Lite feature set added."""
    data = price_data.copy().sort_index()
    close = data["Close"]

    data["daily_return"] = close.pct_change()
    data["sma_20"] = close.rolling(window=20).mean()
    data["sma_50"] = close.rolling(window=50).mean()
    data["ema_20"] = close.ewm(span=20, adjust=False).mean()
    data["rsi_14"] = calculate_rsi(close, window=14)
    data = data.join(calculate_macd(close))

    return data


def add_target(feature_data: pd.DataFrame) -> pd.DataFrame:
    """Add a binary next-day direction target.

    ``1`` means the next trading session's close is higher than today's close.
    ``0`` means it is the same or lower. The last row gets a missing target
    because the next close is not known yet.
    """
    data = feature_data.copy().sort_index()
    next_close = data["Close"].shift(-1)
    data[TARGET_COLUMN] = (next_close > data["Close"]).astype(float)
    data.loc[next_close.isna(), TARGET_COLUMN] = np.nan
    return data


def build_feature_table(price_data: pd.DataFrame) -> pd.DataFrame:
    """Build the complete feature table from cleaned OHLCV data."""
    features = add_technical_indicators(price_data)
    features = add_target(features)
    features = features.replace([np.inf, -np.inf], np.nan)
    return features


def save_features(
    feature_data: pd.DataFrame,
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Save the feature table to ``data/processed/<symbol>_features.csv``."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / f"{symbol.upper()}_features.csv"
    feature_data.to_csv(path, index_label="Date")
    return path


def load_features(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load a saved feature table."""
    path = processed_dir / f"{symbol.upper()}_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature data not found for {symbol} at {path}. "
            "Run `python scripts/run_pipeline.py` first."
        )

    data = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    data.index.name = "Date"
    return data.sort_index()


def build_and_save_features(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load clean data, build features, save them, and return the table."""
    clean = load_clean_data(symbol, processed_dir=processed_dir)
    features = build_feature_table(clean)
    save_features(features, symbol, processed_dir=processed_dir)
    logger.info("Built %d feature rows for %s", len(features), symbol.upper())
    return features
