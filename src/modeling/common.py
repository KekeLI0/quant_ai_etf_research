"""Shared modeling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from src.utils.paths import PROJECT_ROOT, ensure_directory


NON_FEATURE_COLUMNS = {
    "datetime",
    "code",
    "name",
    "category",
    "split",
    "label",
    "feature_set",
    "future_return_1d",
    "benchmark_future_return_1d",
    "future_excess_return_1d",
    "label_outperform",
    "future_return_5d",
    "benchmark_future_return_5d",
    "future_excess_return_5d",
    "label_outperform_5d",
    "close",
    "volume",
    "amount",
}


@dataclass
class ModelArtifact:
    """Serializable model artifact."""

    model_name: str
    estimator: Any
    feature_columns: list[str]
    label_column: str
    metrics: dict[str, float]


def read_model_dataset(path: str | Path = "data/model/model_dataset.parquet") -> pd.DataFrame:
    """Read model dataset and normalize datetime."""
    dataset_path = Path(path)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Model dataset not found: {dataset_path}. Run `python -m src.modeling.build_dataset` first."
        )
    dataset = pd.read_parquet(dataset_path)
    dataset["datetime"] = pd.to_datetime(dataset["datetime"]).dt.normalize()
    return dataset


def infer_feature_columns(dataset: pd.DataFrame) -> list[str]:
    """Infer numeric model feature columns."""
    if "feature_set" in dataset.columns and dataset["feature_set"].notna().any():
        from_feature_set = [
            column
            for column in str(dataset["feature_set"].dropna().iloc[0]).split(",")
            if column and column in dataset.columns and column not in NON_FEATURE_COLUMNS
        ]
        if from_feature_set:
            return from_feature_set

    return [
        column
        for column in dataset.columns
        if column not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(dataset[column])
    ]


def split_dataset(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation, and test dataframes."""
    train = dataset.loc[dataset["split"].eq("train")].copy()
    validation = dataset.loc[dataset["split"].eq("validation")].copy()
    test = dataset.loc[dataset["split"].eq("test")].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Dataset must contain non-empty train, validation, and test splits.")
    return train, validation, test


def evaluate_classifier(estimator: Any, frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, float]:
    """Evaluate a classifier on one split."""
    x_data = frame[feature_columns]
    y_true = frame["label"].astype(int)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        y_pred = estimator.predict(x_data)

    if hasattr(estimator, "predict_proba"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
            y_score = estimator.predict_proba(x_data)[:, 1]
    else:
        y_score = y_pred

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if y_true.nunique() > 1:
        metrics["auc"] = float(roc_auc_score(y_true, y_score))
    else:
        metrics["auc"] = float("nan")
    return metrics


def save_model_artifact(artifact: ModelArtifact, path: str | Path) -> Path:
    """Save model artifact with joblib."""
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    ensure_directory(output_path.parent)
    joblib.dump(artifact, output_path)
    return output_path


def load_model_artifact(path: str | Path) -> ModelArtifact:
    """Load a model artifact."""
    artifact_path = Path(path)
    if not artifact_path.is_absolute():
        artifact_path = PROJECT_ROOT / artifact_path
    return joblib.load(artifact_path)


def metrics_to_rows(model_name: str, split_name: str, metrics: dict[str, float]) -> list[dict[str, str | float]]:
    """Convert metrics dict to long rows."""
    return [
        {
            "model": model_name,
            "split": split_name,
            "metric": metric_name,
            "value": metric_value,
        }
        for metric_name, metric_value in metrics.items()
    ]


def append_markdown_section(path: str | Path, title: str, markdown_table: str) -> Path:
    """Append a section to the model report."""
    report_path = Path(path)
    if not report_path.is_absolute():
        report_path = PROJECT_ROOT / report_path
    ensure_directory(report_path.parent)
    if not report_path.exists():
        report_path.write_text("# Model Report\n\n", encoding="utf-8")
    with report_path.open("a", encoding="utf-8") as file:
        file.write(f"## {title}\n\n")
        file.write(markdown_table)
        file.write("\n\n")
    return report_path
