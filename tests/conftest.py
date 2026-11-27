"""Shared synthetic data fixtures.

The tests never download data from the internet. A deterministic random walk
is enough to exercise cleaning, feature engineering, training, and backtesting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import build_feature_table


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """A deterministic OHLCV table with 320 business days."""
    rng = np.random.default_rng(42)
    periods = 320
    index = pd.bdate_range("2022-01-03", periods=periods)
    index.name = "Date"

    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.015, periods))
    open_price = close * (1.0 + rng.normal(0.0, 0.003, periods))
    high = np.maximum(open_price, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, periods)))
    low = np.minimum(open_price, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, periods)))
    volume = rng.integers(1_000_000, 5_000_000, periods).astype(float)

    return pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=index,
    )


@pytest.fixture
def sample_features(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """The full feature table built from the synthetic price data."""
    return build_feature_table(sample_prices)
