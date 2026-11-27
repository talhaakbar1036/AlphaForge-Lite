"""A small, transparent backtest of a moving-average crossover strategy.

Strategy rule
-------------
Hold the stock when SMA-20 is above SMA-50. Otherwise hold cash.

To avoid look-ahead bias, a signal calculated at today's close can only affect
tomorrow's return. This is implemented with ``position = signal.shift(1)``.
Transaction costs are charged whenever the position changes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data.feature_engineering import load_features
from src.utils.config import (
    BACKTEST_FIGURES_DIR,
    INITIAL_CAPITAL,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TRANSACTION_COST,
)

logger = logging.getLogger(__name__)

REQUIRED_BACKTEST_COLUMNS = ["Close", "daily_return", "sma_20", "sma_50"]


def prepare_backtest_data(feature_data: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up rows that do not have all backtest inputs yet."""
    missing = [column for column in REQUIRED_BACKTEST_COLUMNS if column not in feature_data.columns]
    if missing:
        raise ValueError(
            "Feature table is missing backtest columns: " + ", ".join(missing)
        )

    data = feature_data.dropna(subset=REQUIRED_BACKTEST_COLUMNS).copy()
    if len(data) < 60:
        raise ValueError(
            "Not enough rows for a backtest. Use a longer date range."
        )
    return data


def add_strategy_signals(
    data: pd.DataFrame,
    transaction_cost: float = TRANSACTION_COST,
) -> pd.DataFrame:
    """Add signals, next-day positions, returns, and costs to the data."""
    result = data.copy()

    # Signal known at today's close.
    result["signal"] = (result["sma_20"] > result["sma_50"]).astype(int)

    # The position is applied to the next day's return: no look-ahead.
    result["position"] = result["signal"].shift(1).fillna(0).astype(int)

    # A trade happens when the position changes (buy or sell).
    result["trade"] = result["position"].diff().abs().fillna(result["position"].abs())

    result["strategy_return"] = (
        result["position"] * result["daily_return"] - result["trade"] * transaction_cost
    )
    result["buy_hold_return"] = result["daily_return"]
    return result


def calculate_drawdown(equity: pd.Series) -> float:
    """Return the maximum drawdown as a negative decimal."""
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def calculate_metrics(
    equity: pd.Series,
    initial_capital: float,
    number_of_trades: int,
) -> dict:
    """Calculate the four requested portfolio metrics plus trade count."""
    final_value = float(equity.iloc[-1])
    total_return = final_value / initial_capital - 1.0

    return {
        "initial_capital": round(float(initial_capital), 2),
        "final_value": round(final_value, 2),
        "total_return": round(float(total_return), 4),
        "max_drawdown": round(calculate_drawdown(equity), 4),
        "number_of_trades": int(number_of_trades),
    }


def save_equity_curve_figure(
    results: pd.DataFrame,
    symbol: str,
    initial_capital: float,
    figures_dir: Path,
) -> Path:
    """Save a chart comparing the strategy with buy-and-hold."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{symbol.upper()}_equity_curve.png"

    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.plot(
        results.index,
        results["strategy_equity"],
        label="SMA 20/50 strategy",
        color="#2563eb",
        linewidth=1.3,
    )
    axis.plot(
        results.index,
        results["buy_hold_equity"],
        label="Buy and hold",
        color="#f97316",
        linewidth=1.3,
    )
    axis.axhline(
        initial_capital,
        color="grey",
        linestyle="--",
        linewidth=0.8,
        label="Initial capital",
    )
    axis.set_title(f"{symbol.upper()} - strategy vs buy-and-hold")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio value (USD)")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def run_backtest(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
    figures_dir: Path = BACKTEST_FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
    initial_capital: float = INITIAL_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
) -> dict:
    """Run the SMA crossover backtest for one symbol and save the results."""
    symbol = symbol.upper()
    logger.info("Running backtest for %s", symbol)

    feature_data = load_features(symbol, processed_dir=processed_dir)
    data = prepare_backtest_data(feature_data)
    results = add_strategy_signals(data, transaction_cost=transaction_cost)

    results["strategy_equity"] = initial_capital * (1 + results["strategy_return"]).cumprod()
    results["buy_hold_equity"] = initial_capital * (1 + results["buy_hold_return"]).cumprod()

    number_of_trades = int((results["trade"] > 0).sum())
    strategy_metrics = calculate_metrics(
        results["strategy_equity"],
        initial_capital=initial_capital,
        number_of_trades=number_of_trades,
    )
    buy_hold_metrics = calculate_metrics(
        results["buy_hold_equity"],
        initial_capital=initial_capital,
        number_of_trades=1,
    )

    # Save the time series used by the dashboard.
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_path = processed_dir / f"{symbol}_backtest.csv"
    results.to_csv(results_path, index_label="Date")

    figure_path = save_equity_curve_figure(
        results,
        symbol,
        initial_capital=initial_capital,
        figures_dir=figures_dir,
    )

    report = {
        "symbol": symbol,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "strategy_rule": (
            "Hold the stock when SMA-20 is above SMA-50; otherwise hold cash. "
            "The signal is calculated at the close and applied to the next "
            "session's return."
        ),
        "initial_capital": round(float(initial_capital), 2),
        "transaction_cost": transaction_cost,
        "period": {
            "start": results.index.min().strftime("%Y-%m-%d"),
            "end": results.index.max().strftime("%Y-%m-%d"),
            "trading_days": len(results),
        },
        "strategy": strategy_metrics,
        "buy_and_hold": buy_hold_metrics,
        "disclaimer": (
            "Backtests are simplified simulations. They do not include taxes, "
            "slippage, or every real-world trading cost."
        ),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"backtest_report_{symbol}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Backtest %s: strategy return=%.2f%%, buy-and-hold return=%.2f%%",
        symbol,
        strategy_metrics["total_return"] * 100,
        buy_hold_metrics["total_return"] * 100,
    )

    return {
        "results": results,
        "strategy_metrics": strategy_metrics,
        "buy_hold_metrics": buy_hold_metrics,
        "report": report,
        "report_path": report_path,
        "results_path": results_path,
        "figure_path": figure_path,
    }


def load_backtest_results(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load the saved backtest time series for the dashboard."""
    path = processed_dir / f"{symbol.upper()}_backtest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Backtest results not found for {symbol} at {path}. "
            "Run the backtest first."
        )
    data = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    data.index.name = "Date"
    return data


def load_backtest_report(
    symbol: str,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Load the saved JSON backtest report."""
    path = reports_dir / f"backtest_report_{symbol.upper()}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Backtest report not found for {symbol} at {path}. "
            "Run the backtest first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
