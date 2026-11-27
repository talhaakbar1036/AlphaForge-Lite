"""Tests for chronological splitting, training, evaluation, and saving."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.models.train_model import (
    chronological_split,
    load_model_report,
    load_predictions,
    prepare_dataset,
    train_model,
)
from src.utils.config import FEATURE_COLUMNS


def _write_feature_file(features: pd.DataFrame, directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    features.to_csv(directory / "TEST_features.csv", index_label="Date")


def test_prepare_dataset_drops_incomplete_rows(sample_features: pd.DataFrame) -> None:
    data = sample_features.copy()
    data.iloc[60, data.columns.get_loc(FEATURE_COLUMNS[0])] = np.nan
    data.iloc[70, data.columns.get_loc("target")] = np.nan

    prepared = prepare_dataset(data)

    assert len(prepared) == len(data.dropna(subset=FEATURE_COLUMNS + ["target"]))
    assert prepared["target"].isin([0, 1]).all()


def test_chronological_split_has_no_overlap(sample_features: pd.DataFrame) -> None:
    data = prepare_dataset(sample_features)
    train, test = chronological_split(data, test_size=0.20)

    assert train.index.max() < test.index.min()
    assert len(set(train.index) & set(test.index)) == 0
    assert len(train) + len(test) < len(data)  # one-row gap
    assert len(test) >= 20


def test_train_model_saves_outputs_and_metrics(sample_features: pd.DataFrame, tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    model_dir = tmp_path / "models"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"
    _write_feature_file(sample_features, processed_dir)

    result = train_model(
        "TEST",
        processed_dir=processed_dir,
        model_dir=model_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
    )

    metrics = result["metrics"]
    baseline = result["baseline"]
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert np.array(metrics["confusion_matrix"]).shape == (2, 2)
    assert 0.0 <= baseline["accuracy"] <= 1.0

    assert (processed_dir / "TEST_predictions.csv").exists()
    assert (model_dir / "TEST_random_forest.joblib").exists()
    assert (reports_dir / "model_report_TEST.json").exists()
    assert (figures_dir / "TEST_confusion_matrix.png").exists()
    assert (figures_dir / "TEST_actual_vs_predicted.png").exists()
    assert (figures_dir / "TEST_feature_importance.png").exists()

    predictions = load_predictions("TEST", processed_dir=processed_dir)
    assert len(predictions) == result["report"]["split"]["test_rows"]
    assert set(predictions.columns) == {
        "actual_direction",
        "predicted_direction",
        "probability_up",
        "close",
    }
    assert predictions["probability_up"].between(0, 1).all()


def test_imputer_is_fitted_on_training_rows_only(sample_features: pd.DataFrame, tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    _write_feature_file(sample_features, processed_dir)

    data = prepare_dataset(sample_features)
    train, _ = chronological_split(data, test_size=0.20)
    expected_medians = train[FEATURE_COLUMNS].median().to_numpy()

    result = train_model(
        "TEST",
        processed_dir=processed_dir,
        model_dir=tmp_path / "models",
        figures_dir=tmp_path / "figures",
        reports_dir=tmp_path / "reports",
    )

    imputer = result["model"].named_steps["imputer"]
    np.testing.assert_allclose(imputer.statistics_, expected_medians)


def test_model_report_is_valid_json(sample_features: pd.DataFrame, tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    _write_feature_file(sample_features, processed_dir)

    train_model(
        "TEST",
        processed_dir=processed_dir,
        model_dir=tmp_path / "models",
        figures_dir=tmp_path / "figures",
        reports_dir=reports_dir,
    )

    report_path = reports_dir / "model_report_TEST.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model"] == "RandomForestClassifier"
    assert report["split"]["method"] == "chronological"

    loaded = load_model_report("TEST", reports_dir=reports_dir)
    assert loaded["metrics"]["accuracy"] == report["metrics"]["accuracy"]
