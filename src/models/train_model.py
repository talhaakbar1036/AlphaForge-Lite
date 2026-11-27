"""Train and evaluate a Random Forest direction classifier.

The model predicts whether the next trading session's closing price will be
higher (1) or not (0) than the current session's closing price.

Important safeguards:
* The data is split chronologically, never randomly.
* A one-row gap is left between train and test so the last training label does
  not overlap the test period.
* Missing-value imputation is fitted inside the pipeline on training data only.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.data.feature_engineering import load_features
from src.utils.config import (
    FEATURE_COLUMNS,
    MAX_DEPTH,
    MIN_SAMPLES_LEAF,
    MODEL_DIR,
    MODEL_FIGURES_DIR,
    N_ESTIMATORS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


def prepare_dataset(feature_data: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with a complete feature set and a known target."""
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in feature_data.columns]
    if missing:
        raise ValueError(
            "Feature table is missing required columns: " + ", ".join(missing)
        )

    data = feature_data.dropna(subset=required).copy()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)

    if len(data) < 100:
        raise ValueError(
            "Not enough complete rows to train a model. "
            "Use a longer date range or run the pipeline again."
        )

    return data


def chronological_split(
    data: pd.DataFrame,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data by date and leave a one-row gap between train and test."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    split_index = int(len(data) * (1 - test_size))
    train = data.iloc[: split_index - 1]
    test = data.iloc[split_index:]

    if train.empty or test.empty:
        raise ValueError(
            "The train or test set is empty. Use a longer date range."
        )
    if len(test) < 20:
        raise ValueError(
            "The test set is too small. Use a longer date range so the model "
            "can be evaluated on at least 20 trading days."
        )

    return train, test


def build_model() -> Pipeline:
    """Create the imputation + Random Forest pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS,
                    max_depth=MAX_DEPTH,
                    min_samples_leaf=MIN_SAMPLES_LEAF,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Return the main classification metrics as plain Python values."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def baseline_metrics(y_train: pd.Series, y_test: pd.Series) -> dict:
    """Evaluate a majority-class baseline on the same test rows."""
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_predictions = baseline.predict(np.zeros((len(y_test), 1)))
    return evaluate_predictions(y_test, baseline_predictions)


def save_confusion_matrix_figure(metrics: dict, symbol: str, figures_dir: Path) -> Path:
    """Save a labelled confusion matrix image."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{symbol.upper()}_confusion_matrix.png"

    matrix = np.array(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(5, 4))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Down / flat (0)", "Up (1)"],
    )
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title(f"{symbol.upper()} - confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def save_actual_vs_predicted_figure(
    predictions: pd.DataFrame,
    symbol: str,
    figures_dir: Path,
) -> Path:
    """Save a time-series view of actual and predicted directions."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{symbol.upper()}_actual_vs_predicted.png"

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(
        predictions.index,
        predictions["actual_direction"],
        label="Actual direction",
        color="#0f172a",
        linewidth=1.1,
        drawstyle="steps-post",
    )
    axis.plot(
        predictions.index,
        predictions["predicted_direction"],
        label="Predicted direction",
        color="#f97316",
        linewidth=1.0,
        alpha=0.85,
        drawstyle="steps-post",
    )
    axis.set_yticks([0, 1])
    axis.set_yticklabels(["Down / flat (0)", "Up (1)"])
    axis.set_title(f"{symbol.upper()} - actual vs predicted direction (test period)")
    axis.set_xlabel("Date")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def save_feature_importance_figure(
    feature_importance: dict[str, float],
    symbol: str,
    figures_dir: Path,
) -> Path:
    """Save a horizontal bar chart of the Random Forest importances."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{symbol.upper()}_feature_importance.png"

    names = list(feature_importance.keys())[::-1]
    values = [feature_importance[name] for name in names]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(names, values, color="#2563eb", alpha=0.8)
    axis.set_title(f"{symbol.upper()} - feature importance")
    axis.set_xlabel("Importance")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def train_model(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
    model_dir: Path = MODEL_DIR,
    figures_dir: Path = MODEL_FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
    test_size: float = TEST_SIZE,
) -> dict:
    """Train, evaluate, and save the Random Forest for one symbol."""
    symbol = symbol.upper()
    logger.info("Training Random Forest for %s", symbol)

    feature_data = load_features(symbol, processed_dir=processed_dir)
    data = prepare_dataset(feature_data)
    train, test = chronological_split(data, test_size=test_size)

    x_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    x_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    if y_train.nunique() < 2:
        raise ValueError(
            f"Training data for {symbol} contains only one target class. "
            "Use a longer date range."
        )

    model = build_model()
    model.fit(x_train, y_train)

    predictions_array = model.predict(x_test)
    classifier = model.named_steps["classifier"]
    class_list = list(classifier.classes_)
    if 1 in class_list:
        probability_up = model.predict_proba(x_test)[:, class_list.index(1)]
    else:
        probability_up = np.zeros(len(x_test))

    metrics = evaluate_predictions(y_test, predictions_array)
    baseline = baseline_metrics(y_train, y_test)

    predictions = pd.DataFrame(
        {
            "actual_direction": y_test.to_numpy(),
            "predicted_direction": predictions_array,
            "probability_up": probability_up,
            "close": test["Close"].to_numpy(),
        },
        index=test.index,
    )
    predictions.index.name = "Date"

    importances = classifier.feature_importances_
    feature_importance = {
        name: float(value)
        for name, value in sorted(
            zip(FEATURE_COLUMNS, importances),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    # Save predictions for the dashboard.
    processed_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = processed_dir / f"{symbol}_predictions.csv"
    predictions.to_csv(predictions_path, index_label="Date")

    # Save the trained pipeline so it can be reused later.
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{symbol}_random_forest.joblib"
    joblib.dump(model, model_path)

    # Save figures.
    confusion_path = save_confusion_matrix_figure(metrics, symbol, figures_dir)
    prediction_figure_path = save_actual_vs_predicted_figure(predictions, symbol, figures_dir)
    importance_path = save_feature_importance_figure(feature_importance, symbol, figures_dir)

    report = {
        "symbol": symbol,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model": "RandomForestClassifier",
        "target": "1 if the next close is higher than the current close, else 0",
        "features": FEATURE_COLUMNS,
        "split": {
            "method": "chronological",
            "test_size": test_size,
            "gap_rows": 1,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_start": train.index.min().strftime("%Y-%m-%d"),
            "train_end": train.index.max().strftime("%Y-%m-%d"),
            "test_start": test.index.min().strftime("%Y-%m-%d"),
            "test_end": test.index.max().strftime("%Y-%m-%d"),
        },
        "hyperparameters": {
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "min_samples_leaf": MIN_SAMPLES_LEAF,
            "random_state": RANDOM_STATE,
        },
        "metrics": metrics,
        "baseline": baseline,
        "feature_importance": feature_importance,
        "figures": [
            confusion_path.name,
            prediction_figure_path.name,
            importance_path.name,
        ],
        "disclaimer": (
            "This model is an educational experiment. Stock direction is very "
            "hard to predict and past performance does not guarantee future results."
        ),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"model_report_{symbol}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Finished %s: accuracy=%.3f, baseline=%.3f",
        symbol,
        metrics["accuracy"],
        baseline["accuracy"],
    )

    return {
        "model": model,
        "predictions": predictions,
        "metrics": metrics,
        "baseline": baseline,
        "report": report,
        "report_path": report_path,
        "model_path": model_path,
    }


def load_predictions(
    symbol: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load saved test-period predictions for the dashboard."""
    path = processed_dir / f"{symbol.upper()}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Predictions not found for {symbol} at {path}. "
            "Train the model first."
        )
    data = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    data.index.name = "Date"
    return data


def load_model_report(
    symbol: str,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Load the saved JSON model report."""
    path = reports_dir / f"model_report_{symbol.upper()}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Model report not found for {symbol} at {path}. "
            "Train the model first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
