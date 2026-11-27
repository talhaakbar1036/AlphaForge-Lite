"""Central configuration for AlphaForge Lite.

Every module imports paths and constants from this file. Keeping them in one
place means the project never hardcodes absolute paths in individual scripts.
"""

from pathlib import Path

# The project root is two levels above this file: src/utils/config.py -> src -> root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Data locations
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "stocks"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# ---------------------------------------------------------------------------
# Output locations
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"

FIGURES_DIR = PROJECT_ROOT / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
MODEL_FIGURES_DIR = FIGURES_DIR / "model"
BACKTEST_FIGURES_DIR = FIGURES_DIR / "backtest"

REPORTS_DIR = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Stock universe and date range
# ---------------------------------------------------------------------------
STOCK_UNIVERSE = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]
DEFAULT_SYMBOL = "AAPL"
START_DATE = "2018-01-01"

# ---------------------------------------------------------------------------
# Feature and target definitions
# ---------------------------------------------------------------------------
# These are the only model inputs. Every one is calculated from information
# available at the current day's close.
FEATURE_COLUMNS = [
    "daily_return",
    "sma_20",
    "sma_50",
    "ema_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
]
TARGET_COLUMN = "target"

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_ESTIMATORS = 200
MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 10

# ---------------------------------------------------------------------------
# Backtest settings
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 10_000.0
TRANSACTION_COST = 0.001  # 0.1% charged whenever the position changes
