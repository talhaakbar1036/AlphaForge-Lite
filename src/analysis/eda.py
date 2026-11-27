"""Exploratory Data Analysis (EDA) and reusable chart helpers.

The functions in this module are used by the pipeline script, the notebooks,
and the Streamlit dashboard. Each chart function returns a matplotlib figure;
``run_eda`` saves the figures and writes a short Markdown report.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # safe for servers and Streamlit

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.data_processor import load_clean_data
from src.utils.config import EDA_FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

logger = logging.getLogger(__name__)


def price_figure(data: pd.DataFrame, symbol: str) -> plt.Figure:
    """Closing price over time."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(data.index, data["Close"], color="#2563eb", linewidth=1.4)
    ax.set_title(f"{symbol.upper()} - closing price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def returns_figure(data: pd.DataFrame, symbol: str) -> plt.Figure:
    """Daily returns over time and their distribution."""
    returns = data["Close"].pct_change().dropna()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(returns.index, returns, color="#0f766e", linewidth=0.8)
    axes[0].axhline(0, color="grey", linewidth=0.8)
    axes[0].set_title(f"{symbol.upper()} - daily returns")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Return")
    axes[0].grid(alpha=0.3)

    axes[1].hist(returns, bins=60, color="#0ea5e9", alpha=0.8)
    axes[1].axvline(
        returns.mean(),
        color="#dc2626",
        linestyle="--",
        linewidth=1,
        label=f"Mean: {returns.mean():.4f}",
    )
    axes[1].set_title("Distribution of daily returns")
    axes[1].set_xlabel("Daily return")
    axes[1].set_ylabel("Number of days")
    axes[1].legend()

    fig.tight_layout()
    return fig


def volume_figure(data: pd.DataFrame, symbol: str) -> plt.Figure:
    """Trading volume with a 20-day average line."""
    volume = data["Volume"]
    average_volume = volume.rolling(20).mean()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(volume.index, volume, color="#94a3b8", alpha=0.4, label="Daily volume")
    ax.plot(average_volume.index, average_volume, color="#f97316", linewidth=1.2, label="20-day average")
    ax.set_title(f"{symbol.upper()} - trading volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Shares traded")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def moving_average_figure(data: pd.DataFrame, symbol: str) -> plt.Figure:
    """Closing price with SMA-20, SMA-50, and EMA-20."""
    close = data["Close"]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(close.index, close, color="#0f172a", linewidth=1.2, label="Close")
    ax.plot(close.index, close.rolling(20).mean(), color="#2563eb", linewidth=1.0, label="SMA-20")
    ax.plot(close.index, close.rolling(50).mean(), color="#dc2626", linewidth=1.0, label="SMA-50")
    ax.plot(close.index, close.ewm(span=20, adjust=False).mean(), color="#16a34a", linewidth=1.0, label="EMA-20")
    ax.set_title(f"{symbol.upper()} - moving averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def rsi_figure(features: pd.DataFrame, symbol: str) -> plt.Figure:
    """RSI-14 with the usual 30/70 guide lines."""
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(features.index, features["rsi_14"], color="#7c3aed", linewidth=1.0)
    ax.axhline(70, color="#dc2626", linestyle="--", linewidth=0.9)
    ax.axhline(30, color="#16a34a", linestyle="--", linewidth=0.9)
    ax.fill_between(features.index, 70, 100, color="#dc2626", alpha=0.05)
    ax.fill_between(features.index, 0, 30, color="#16a34a", alpha=0.05)
    ax.set_ylim(0, 100)
    ax.set_title(f"{symbol.upper()} - RSI (14)")
    ax.set_xlabel("Date")
    ax.set_ylabel("RSI")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def macd_figure(features: pd.DataFrame, symbol: str) -> plt.Figure:
    """MACD line, signal line, and histogram."""
    histogram = features["macd_hist"].fillna(0)
    colors = np.where(histogram >= 0, "#16a34a", "#dc2626")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(features.index, histogram, color=colors, alpha=0.35, width=1.0, label="Histogram")
    ax.plot(features.index, features["macd"], color="#2563eb", linewidth=1.0, label="MACD")
    ax.plot(features.index, features["macd_signal"], color="#f97316", linewidth=1.0, label="Signal")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title(f"{symbol.upper()} - MACD (12, 26, 9)")
    ax.set_xlabel("Date")
    ax.set_ylabel("MACD")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def correlation_matrix(price_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Correlation of daily returns across stocks."""
    close_prices = {
        symbol: data["Close"]
        for symbol, data in price_data.items()
        if "Close" in data.columns
    }
    if len(close_prices) < 2:
        raise ValueError("At least two stocks are needed for a correlation heatmap.")

    close_frame = pd.DataFrame(close_prices).sort_index()
    returns = close_frame.pct_change().dropna(how="all")
    return returns.corr(min_periods=30)


def correlation_figure(correlation: pd.DataFrame) -> plt.Figure:
    """Heatmap for a correlation matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Daily-return correlation")
    fig.tight_layout()
    return fig


def descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Basic descriptive statistics for OHLCV data and daily returns."""
    stats = data[["Open", "High", "Low", "Close", "Volume"]].copy()
    stats["daily_return"] = stats["Close"].pct_change()
    return stats.describe().T


def summarize(data: pd.DataFrame, symbol: str) -> dict:
    """One-row summary used in reports and dashboards."""
    returns = data["Close"].pct_change().dropna()
    total_return = data["Close"].iloc[-1] / data["Close"].iloc[0] - 1.0
    annual_volatility = returns.std() * np.sqrt(252)

    return {
        "symbol": symbol.upper(),
        "rows": len(data),
        "start": data.index.min().strftime("%Y-%m-%d"),
        "end": data.index.max().strftime("%Y-%m-%d"),
        "missing_pct": round(float(data.isna().mean().mean() * 100), 2),
        "total_return": round(float(total_return), 4),
        "annual_volatility": round(float(annual_volatility), 4),
    }


def save_figure(figure: plt.Figure, path: Path) -> Path:
    """Save a figure and close it so repeated runs do not leak memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def _write_markdown_report(
    summary: pd.DataFrame,
    loaded_data: dict[str, pd.DataFrame],
    correlation: pd.DataFrame,
    figures: list[Path],
    figures_dir: Path,
    report_path: Path,
) -> None:
    """Write a beginner-friendly Markdown EDA report."""
    lines = [
        "# AlphaForge Lite - Exploratory Data Analysis Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Data summary",
        "",
        "| Symbol | Rows | Start | End | Missing % | Total return | Annual volatility |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"| {row['symbol']} | {row['rows']} | {row['start']} | {row['end']} | "
            f"{row['missing_pct']} | {row['total_return']:.2%} | {row['annual_volatility']:.2%} |"
        )

    lines += ["", "## Descriptive statistics", ""]
    for symbol, data in loaded_data.items():
        stats = descriptive_statistics(data).round(4)
        lines += [f"### {symbol.upper()}", "", "```", stats.to_string(), "```", ""]

    if not correlation.empty:
        lines += ["## Highest daily-return correlations", ""]
        pairs: list[tuple[str, str, float]] = []
        columns = list(correlation.columns)
        for index, first in enumerate(columns):
            for second in columns[index + 1 :]:
                value = correlation.loc[first, second]
                if pd.notna(value):
                    pairs.append((first, second, float(value)))
        pairs.sort(key=lambda item: abs(item[2]), reverse=True)

        lines += ["| Pair | Correlation |", "|---|---:|"]
        for first, second, value in pairs[:10]:
            lines.append(f"| {first} - {second} | {value:.3f} |")
        lines.append("")

    lines += ["## Generated figures", ""]
    for figure in figures:
        lines.append(f"- `figures/eda/{figure.relative_to(figures_dir).as_posix()}`")

    lines += [
        "",
        "---",
        "_This report is for learning and research only. It is not investment advice._",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_eda(
    symbols: list[str],
    processed_dir: Path = PROCESSED_DATA_DIR,
    figures_dir: Path = EDA_FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Run the EDA workflow for the given symbols and save all outputs."""
    loaded_data: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []
    figures: list[Path] = []

    for symbol in symbols:
        symbol = symbol.upper()
        try:
            data = load_clean_data(symbol, processed_dir=processed_dir)
        except FileNotFoundError as exc:
            logger.warning("Skipping EDA for %s: %s", symbol, exc)
            continue

        loaded_data[symbol] = data
        summary_rows.append(summarize(data, symbol))

        figures.append(save_figure(price_figure(data, symbol), figures_dir / f"{symbol}_price.png"))
        figures.append(save_figure(returns_figure(data, symbol), figures_dir / f"{symbol}_daily_returns.png"))
        figures.append(save_figure(volume_figure(data, symbol), figures_dir / f"{symbol}_volume.png"))
        figures.append(save_figure(moving_average_figure(data, symbol), figures_dir / f"{symbol}_moving_averages.png"))

    if not loaded_data:
        raise ValueError(
            "No cleaned data was available for EDA. Run the preprocessing step first."
        )

    correlation = pd.DataFrame()
    if len(loaded_data) >= 2:
        correlation = correlation_matrix(loaded_data)
        figures.append(save_figure(correlation_figure(correlation), figures_dir / "correlation_heatmap.png"))

    summary = pd.DataFrame(summary_rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "eda_summary.csv"
    summary.to_csv(summary_path, index=False)

    report_path = reports_dir / "eda_report.md"
    _write_markdown_report(summary, loaded_data, correlation, figures, figures_dir, report_path)

    logger.info("EDA finished: %d figures, report at %s", len(figures), report_path)
    return {
        "summary": summary,
        "correlation": correlation,
        "figures": figures,
        "report_path": report_path,
        "summary_path": summary_path,
    }
