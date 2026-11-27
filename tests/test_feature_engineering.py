"""Tests for technical indicators, targets, and feature storage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import (
    build_feature_table,
    calculate_macd,
    calculate_rsi,
    load_features,
    save_features,
)
from src.utils.config import FEATURE_COLUMNS


def test_feature_table_has_expected_columns_and_rsi_bounds(sample_prices: pd.DataFrame) -> None:
    features = build_feature_table(sample_prices)

    for column in FEATURE_COLUMNS:
        assert column in features.columns

    rsi = features["rsi_14"].dropna()
    assert not rsi.empty
    assert rsi.between(0, 100).all()
    assert features["sma_20"].notna().sum() > 0
    assert features["sma_50"].notna().sum() > 0


def test_rsi_is_100_for_a_strictly_rising_series() -> None:
    close = pd.Series(np.arange(1.0, 120.0))
    rsi = calculate_rsi(close, window=14)
    assert rsi.dropna().iloc[-1] == pytest.approx(100.0)


def test_macd_histogram_is_the_gap_between_lines(sample_prices: pd.DataFrame) -> None:
    macd = calculate_macd(sample_prices["Close"])
    expected = macd["macd"] - macd["macd_signal"]
    pd.testing.assert_series_equal(macd["macd_hist"], expected, check_names=False)


def test_target_uses_the_next_day_close(sample_prices: pd.DataFrame) -> None:
    features = build_feature_table(sample_prices)
    expected = (features["Close"].shift(-1) > features["Close"]).astype(float)
    expected.iloc[-1] = np.nan

    pd.testing.assert_series_equal(
        features["target"],
        expected,
        check_names=False,
    )
    assert pd.isna(features["target"].iloc[-1])


def test_features_do_not_use_future_prices(sample_prices: pd.DataFrame) -> None:
    original = build_feature_table(sample_prices)

    changed_prices = sample_prices.copy()
    change_date = changed_prices.index[250]
    changed_prices.loc[change_date, "Close"] *= 1.5
    changed = build_feature_table(changed_prices)

    rows_before_change = changed.index < change_date
    pd.testing.assert_frame_equal(
        original.loc[rows_before_change, FEATURE_COLUMNS],
        changed.loc[rows_before_change, FEATURE_COLUMNS],
    )


def test_save_and_load_features(sample_features: pd.DataFrame, tmp_path) -> None:
    path = save_features(sample_features, "TEST", processed_dir=tmp_path)
    assert path.exists()

    loaded = load_features("TEST", processed_dir=tmp_path)
    pd.testing.assert_frame_equal(
        sample_features,
        loaded,
        check_dtype=False,
        check_freq=False,
    )


def test_load_features_missing_file_has_helpful_message(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Run `python scripts/run_pipeline.py`"):
        load_features("NOPE", processed_dir=tmp_path)
