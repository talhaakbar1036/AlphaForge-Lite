"""Tests for the EDA chart helpers and report generation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.eda import (
    correlation_matrix,
    descriptive_statistics,
    run_eda,
    summarize,
)


def test_descriptive_statistics_shape(sample_prices: pd.DataFrame) -> None:
    stats = descriptive_statistics(sample_prices)
    assert "daily_return" in stats.index
    assert {"count", "mean", "std", "min", "max"}.issubset(stats.columns)


def test_summary_values(sample_prices: pd.DataFrame) -> None:
    summary = summarize(sample_prices, "TEST")
    assert summary["symbol"] == "TEST"
    assert summary["rows"] == len(sample_prices)
    assert summary["missing_pct"] == 0.0
    assert summary["start"] <= summary["end"]


def test_correlation_matrix_bounds(sample_prices: pd.DataFrame) -> None:
    other = sample_prices.copy()
    other["Close"] = other["Close"] * 1.05
    correlation = correlation_matrix({"AAA": sample_prices, "BBB": other})

    assert correlation.shape == (2, 2)
    assert correlation.loc["AAA", "AAA"] == 1.0
    assert correlation.loc["AAA", "BBB"] == pytest.approx(1.0)


def test_run_eda_saves_figures_and_report(
    sample_prices: pd.DataFrame,
    tmp_path,
) -> None:
    processed_dir = tmp_path / "processed"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)

    for symbol in ("AAA", "BBB"):
        sample_prices.to_csv(processed_dir / f"{symbol}_clean.csv", index_label="Date")

    result = run_eda(
        ["AAA", "BBB"],
        processed_dir=processed_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
    )

    assert len(result["summary"]) == 2
    assert result["correlation"].shape == (2, 2)
    assert (figures_dir / "AAA_price.png").exists()
    assert (figures_dir / "AAA_daily_returns.png").exists()
    assert (figures_dir / "AAA_volume.png").exists()
    assert (figures_dir / "AAA_moving_averages.png").exists()
    assert (figures_dir / "correlation_heatmap.png").exists()
    assert (reports_dir / "eda_report.md").exists()
    assert (reports_dir / "eda_summary.csv").exists()
