"""Tests for the SMA crossover strategy and backtest metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.backtester import (
    add_strategy_signals,
    calculate_drawdown,
    calculate_metrics,
    load_backtest_report,
    load_backtest_results,
    prepare_backtest_data,
    run_backtest,
)


def _write_feature_file(features: pd.DataFrame, directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    features.to_csv(directory / "TEST_features.csv", index_label="Date")


def test_positions_use_the_previous_day_signal(sample_features: pd.DataFrame) -> None:
    data = prepare_backtest_data(sample_features)
    result = add_strategy_signals(data)

    assert result["position"].iloc[0] == 0
    np.testing.assert_array_equal(
        result["position"].iloc[1:].to_numpy(),
        result["signal"].iloc[:-1].to_numpy(),
    )


def test_drawdown_for_a_known_equity_curve() -> None:
    equity = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert calculate_drawdown(equity) == pytest.approx(-0.25)


def test_metrics_contain_required_values() -> None:
    equity = pd.Series([10_000.0, 10_500.0, 9_800.0, 11_000.0])
    metrics = calculate_metrics(equity, initial_capital=10_000.0, number_of_trades=4)

    assert metrics["initial_capital"] == 10_000.0
    assert metrics["final_value"] == 11_000.0
    assert metrics["total_return"] == pytest.approx(0.10)
    assert metrics["max_drawdown"] < 0
    assert metrics["number_of_trades"] == 4


def test_transaction_costs_reduce_strategy_returns(sample_features: pd.DataFrame) -> None:
    data = prepare_backtest_data(sample_features)
    free = add_strategy_signals(data, transaction_cost=0.0)
    costly = add_strategy_signals(data, transaction_cost=0.01)

    assert (free["trade"] > 0).any()
    assert costly["strategy_return"].sum() < free["strategy_return"].sum()


def test_run_backtest_saves_outputs(sample_features: pd.DataFrame, tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"
    _write_feature_file(sample_features, processed_dir)

    result = run_backtest(
        "TEST",
        processed_dir=processed_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
        initial_capital=10_000.0,
        transaction_cost=0.001,
    )

    assert result["strategy_metrics"]["initial_capital"] == 10_000.0
    assert result["strategy_metrics"]["final_value"] > 0
    assert result["strategy_metrics"]["max_drawdown"] <= 0
    assert result["buy_hold_metrics"]["final_value"] > 0

    assert (processed_dir / "TEST_backtest.csv").exists()
    assert (figures_dir / "TEST_equity_curve.png").exists()
    assert (reports_dir / "backtest_report_TEST.json").exists()

    results = load_backtest_results("TEST", processed_dir=processed_dir)
    assert {"strategy_equity", "buy_hold_equity", "position"}.issubset(results.columns)

    report = load_backtest_report("TEST", reports_dir=reports_dir)
    assert report["strategy"]["initial_capital"] == 10_000.0
    assert "SMA-20" in report["strategy_rule"]


def test_prepare_backtest_data_rejects_short_history(sample_features: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Not enough rows"):
        prepare_backtest_data(sample_features.head(30))
