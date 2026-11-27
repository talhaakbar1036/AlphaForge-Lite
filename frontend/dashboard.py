"""AlphaForge Lite - Streamlit dashboard.

Run from the project root:
    streamlit run frontend/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.eda import (
    correlation_figure,
    correlation_matrix,
    descriptive_statistics,
    macd_figure,
    moving_average_figure,
    price_figure,
    returns_figure,
    rsi_figure,
    summarize,
    volume_figure,
)
from src.data.data_processor import load_clean_data
from src.data.feature_engineering import load_features
from src.models.train_model import load_model_report, load_predictions
from src.portfolio.backtester import (
    load_backtest_report,
    load_backtest_results,
)
from src.utils.config import (
    BACKTEST_FIGURES_DIR,
    DEFAULT_SYMBOL,
    MODEL_FIGURES_DIR,
    STOCK_UNIVERSE,
)

st.set_page_config(
    page_title="AlphaForge Lite",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISCLAIMER = (
    "AlphaForge Lite is an educational project. It is not financial advice, "
    "and the model cannot guarantee future market direction."
)


@st.cache_data(show_spinner=False)
def cached_clean_data(symbol: str) -> pd.DataFrame | None:
    try:
        return load_clean_data(symbol)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_features(symbol: str) -> pd.DataFrame | None:
    try:
        return load_features(symbol)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_model_report(symbol: str) -> dict | None:
    try:
        return load_model_report(symbol)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_predictions(symbol: str) -> pd.DataFrame | None:
    try:
        return load_predictions(symbol)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_backtest_results(symbol: str) -> pd.DataFrame | None:
    try:
        return load_backtest_results(symbol)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_backtest_report(symbol: str) -> dict | None:
    try:
        return load_backtest_report(symbol)
    except FileNotFoundError:
        return None


def format_percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.2%}"


def format_money(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"${value:,.2f}"


def show_figure(figure: plt.Figure) -> None:
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def show_figure_file(path: Path) -> None:
    if path.exists():
        st.image(str(path))
    else:
        st.info("This chart has not been generated yet. Run the pipeline first.")


def show_pipeline_help() -> None:
    st.warning(
        "No processed data was found for this stock. Run the pipeline first:\n\n"
        "```bash\npython scripts/run_pipeline.py\n```\n\n"
        "Then refresh this page."
    )
    st.code(
        "python scripts/run_pipeline.py\nstreamlit run frontend/dashboard.py",
        language="bash",
    )


def render_overview(symbol: str, data: pd.DataFrame) -> None:
    st.subheader("Overview")
    st.markdown(
        "AlphaForge Lite walks through a complete, small data-science workflow: "
        "collect prices, clean them, explore the data, build technical features, "
        "train a Random Forest, evaluate it, and compare a simple strategy with "
        "buy-and-hold."
    )

    left, right = st.columns([1.35, 1])

    with left:
        show_figure(price_figure(data, symbol))

    with right:
        summary = summarize(data, symbol)
        summary_table = pd.DataFrame(
            [
                ("Rows", f"{summary['rows']:,}"),
                ("Start", summary["start"]),
                ("End", summary["end"]),
                ("Missing values", f"{summary['missing_pct']}%"),
                ("Total return", format_percent(summary["total_return"])),
                ("Annual volatility", format_percent(summary["annual_volatility"])),
            ],
            columns=["Item", "Value"],
        )
        st.markdown("#### Dataset snapshot")
        st.dataframe(summary_table, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Correlation across the stock universe")
    all_data = {}
    for ticker in STOCK_UNIVERSE:
        frame = cached_clean_data(ticker)
        if frame is not None:
            all_data[ticker] = frame

    if len(all_data) >= 2:
        correlation = correlation_matrix(all_data)
        show_figure(correlation_figure(correlation))
        st.caption(
            "Correlation is calculated from daily returns. A value near 1 means "
            "the stocks tend to move together; a value near 0 means they move more independently."
        )
    else:
        st.info(
            "Run the pipeline for at least two stocks to see the correlation heatmap."
        )


def render_stock_explorer(symbol: str, data: pd.DataFrame) -> None:
    st.subheader("Stock Explorer")
    st.caption(f"Historical daily data for {symbol}. Prices are adjusted for splits and dividends.")

    show_figure(price_figure(data, symbol))
    show_figure(returns_figure(data, symbol))
    show_figure(volume_figure(data, symbol))

    st.markdown("#### Descriptive statistics")
    stats = descriptive_statistics(data).round(4)
    st.dataframe(stats, use_container_width=True)


def render_technical_indicators(symbol: str, data: pd.DataFrame) -> None:
    st.subheader("Technical Indicators")
    features = cached_features(symbol)
    if features is None:
        st.info("Technical indicators are not available yet. Run the pipeline first.")
        return

    show_figure(moving_average_figure(data, symbol))
    st.caption(
        "SMA-20 and SMA-50 are simple moving averages. EMA-20 gives more weight "
        "to recent prices. A price above a moving average is often described as an uptrend."
    )

    show_figure(rsi_figure(features, symbol))
    st.caption(
        "RSI-14 measures the speed of recent price changes on a 0-100 scale. "
        "Values above 70 are often called overbought; values below 30 oversold."
    )

    show_figure(macd_figure(features, symbol))
    st.caption(
        "MACD compares a fast and a slow exponential moving average. "
        "The histogram shows the gap between the MACD line and its signal line."
    )

    latest = features.iloc[-1]
    latest_table = pd.DataFrame(
        [
            ("Close", f"${latest['Close']:,.2f}"),
            ("SMA-20", f"${latest['sma_20']:,.2f}"),
            ("SMA-50", f"${latest['sma_50']:,.2f}"),
            ("EMA-20", f"${latest['ema_20']:,.2f}"),
            ("RSI-14", f"{latest['rsi_14']:.2f}"),
            ("MACD", f"{latest['macd']:.4f}"),
            ("MACD signal", f"{latest['macd_signal']:.4f}"),
        ],
        columns=["Indicator", "Latest value"],
    )
    st.markdown("#### Latest indicator values")
    st.dataframe(latest_table, use_container_width=True)


def render_machine_learning(symbol: str) -> None:
    st.subheader("Machine Learning Results")
    report = cached_model_report(symbol)
    predictions = cached_predictions(symbol)

    if report is None:
        st.info(
            "No model report was found. Train the model with:\n\n"
            "```bash\npython scripts/run_pipeline.py\n```"
        )
        return

    metrics = report["metrics"]
    baseline = report["baseline"]
    split = report["split"]
    edge = metrics["accuracy"] - baseline["accuracy"]

    columns = st.columns(5)
    columns[0].metric("Accuracy", format_percent(metrics["accuracy"]))
    columns[1].metric("Precision", format_percent(metrics["precision"]))
    columns[2].metric("Recall", format_percent(metrics["recall"]))
    columns[3].metric("F1-score", format_percent(metrics["f1"]))
    columns[4].metric(
        "Baseline accuracy",
        format_percent(baseline["accuracy"]),
        delta=format_percent(edge),
    )

    st.caption(
        f"Chronological split: {split['train_rows']} training rows "
        f"({split['train_start']} to {split['train_end']}) and "
        f"{split['test_rows']} test rows ({split['test_start']} to {split['test_end']}). "
        "The model is always trained on the past and tested on the future."
    )

    st.markdown("#### Confusion matrix")
    show_figure_file(MODEL_FIGURES_DIR / f"{symbol}_confusion_matrix.png")

    st.markdown("#### Actual vs predicted direction")
    show_figure_file(MODEL_FIGURES_DIR / f"{symbol}_actual_vs_predicted.png")

    if predictions is not None:
        with st.expander("View recent test-period predictions"):
            table = predictions.tail(25).copy()
            table.index = table.index.strftime("%Y-%m-%d")
            table = table.rename(
                columns={
                    "actual_direction": "Actual (0/1)",
                    "predicted_direction": "Predicted (0/1)",
                    "probability_up": "Probability of up",
                    "close": "Close",
                }
            )
            st.dataframe(table.round(4), use_container_width=True)

    st.markdown("#### Feature importance")
    show_figure_file(MODEL_FIGURES_DIR / f"{symbol}_feature_importance.png")

    with st.expander("How to interpret these metrics"):
        st.markdown(
            """
- **Accuracy**: the share of test days where the direction was predicted correctly.
- **Precision**: when the model predicted "up", how often it was actually up.
- **Recall**: of all the actual "up" days, how many the model found.
- **F1-score**: a balance between precision and recall.
- **Baseline**: a simple model that always predicts the most common class in the
  training data. A useful model should beat this baseline, but a small edge is
  not a guarantee of future performance.
- **Confusion matrix**: shows correct and incorrect predictions for each class.
"""
        )

    st.warning(
        "The model is an educational experiment. It uses only simple technical "
        "indicators and daily data. Do not use it for real trading decisions."
    )


def render_backtesting(symbol: str) -> None:
    st.subheader("Strategy Backtesting")
    report = cached_backtest_report(symbol)
    results = cached_backtest_results(symbol)

    if report is None or results is None:
        st.info(
            "No backtest results were found. Run the pipeline first:\n\n"
            "```bash\npython scripts/run_pipeline.py\n```"
        )
        return

    strategy = report["strategy"]
    buy_hold = report["buy_and_hold"]

    st.markdown(
        f"**Rule:** {report['strategy_rule']}  \n"
        f"**Transaction cost:** {report['transaction_cost']:.2%} per position change  \n"
        f"**Period:** {report['period']['start']} to {report['period']['end']} "
        f"({report['period']['trading_days']} trading days)"
    )

    st.markdown("#### Strategy vs buy-and-hold")
    comparison = pd.DataFrame(
        [
            (
                "Final portfolio value",
                format_money(strategy["final_value"]),
                format_money(buy_hold["final_value"]),
            ),
            (
                "Total return",
                format_percent(strategy["total_return"]),
                format_percent(buy_hold["total_return"]),
            ),
            (
                "Maximum drawdown",
                format_percent(strategy["max_drawdown"]),
                format_percent(buy_hold["max_drawdown"]),
            ),
            (
                "Number of trades",
                f"{strategy['number_of_trades']:,}",
                f"{buy_hold['number_of_trades']:,}",
            ),
        ],
        columns=["Metric", "SMA 20/50 strategy", "Buy and hold"],
    )
    st.dataframe(comparison, use_container_width=True)

    st.markdown(
        f"Initial capital for both approaches: **{format_money(report['initial_capital'])}**."
    )
    show_figure_file(BACKTEST_FIGURES_DIR / f"{symbol}_equity_curve.png")

    st.caption(
        "The strategy holds the stock only when SMA-20 is above SMA-50. "
        "The signal is applied to the next trading day, which avoids look-ahead bias."
    )
    st.warning(
        "A backtest is a simplified simulation. It does not include taxes, "
        "slippage, or every real-world cost, and past results do not guarantee future returns."
    )


def main() -> None:
    st.title("AlphaForge Lite")
    st.caption("A beginner-friendly stock market analysis and prediction platform.")

    with st.sidebar:
        st.header("Settings")
        symbol = st.selectbox(
            "Choose a stock",
            options=STOCK_UNIVERSE,
            index=STOCK_UNIVERSE.index(DEFAULT_SYMBOL),
        )
        st.markdown("---")
        st.markdown("#### How to use")
        st.markdown(
            "1. Run `python scripts/run_pipeline.py`.\n"
            "2. Start this dashboard.\n"
            "3. Pick a stock and explore the tabs."
        )
        st.markdown("---")
        st.caption(DISCLAIMER)

    data = cached_clean_data(symbol)
    if data is None:
        show_pipeline_help()
        st.stop()

    latest_close = float(data["Close"].iloc[-1])
    previous_close = float(data["Close"].iloc[-2]) if len(data) > 1 else latest_close
    daily_change = latest_close / previous_close - 1.0
    latest_volume = float(data["Volume"].iloc[-1])

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Latest close",
        f"${latest_close:,.2f}",
        delta=f"{daily_change:+.2%}",
    )
    metric_columns[1].metric("Latest volume", f"{latest_volume:,.0f}")
    metric_columns[2].metric("First date", data.index.min().strftime("%Y-%m-%d"))
    metric_columns[3].metric("Last date", data.index.max().strftime("%Y-%m-%d"))

    overview_tab, explorer_tab, indicators_tab, ml_tab, backtest_tab = st.tabs(
        [
            "Overview",
            "Stock Explorer",
            "Technical Indicators",
            "Machine Learning",
            "Strategy Backtesting",
        ]
    )

    with overview_tab:
        render_overview(symbol, data)
    with explorer_tab:
        render_stock_explorer(symbol, data)
    with indicators_tab:
        render_technical_indicators(symbol, data)
    with ml_tab:
        render_machine_learning(symbol)
    with backtest_tab:
        render_backtesting(symbol)

    st.markdown("---")
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
