"""Tests for loading, cleaning, validating, and saving price data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.data_processor import (
    clean_price_data,
    load_clean_data,
    save_clean_data,
    validate_required_columns,
)


def test_clean_price_data_sorts_deduplicates_and_fills(sample_prices: pd.DataFrame) -> None:
    dirty = pd.concat([sample_prices, sample_prices.iloc[[-1]]])
    dirty = dirty.sample(frac=1.0, random_state=1)
    dirty.iloc[10, dirty.columns.get_loc("Close")] = np.nan

    cleaned = clean_price_data(dirty, "TEST")

    assert cleaned.index.is_monotonic_increasing
    assert cleaned.index.is_unique
    assert not cleaned["Close"].isna().any()
    assert list(cleaned.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_clean_price_data_accepts_date_column(sample_prices: pd.DataFrame) -> None:
    frame = sample_prices.reset_index()
    cleaned = clean_price_data(frame, "TEST")
    assert isinstance(cleaned.index, pd.DatetimeIndex)
    assert cleaned.index.name == "Date"


def test_validate_required_columns_raises(sample_prices: pd.DataFrame) -> None:
    broken = sample_prices.drop(columns=["Volume"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_required_columns(broken, "TEST")


def test_save_and_load_clean_data(sample_prices: pd.DataFrame, tmp_path) -> None:
    cleaned = clean_price_data(sample_prices, "TEST")
    path = save_clean_data(cleaned, "TEST", processed_dir=tmp_path)

    assert path.exists()
    loaded = load_clean_data("TEST", processed_dir=tmp_path)
    pd.testing.assert_frame_equal(cleaned, loaded, check_dtype=False, check_freq=False)


def test_load_clean_data_missing_file_has_helpful_message(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Run `python scripts/run_pipeline.py`"):
        load_clean_data("NOPE", processed_dir=tmp_path)
