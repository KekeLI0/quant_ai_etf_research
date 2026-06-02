"""Train Logistic Regression and Random Forest baseline models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_collector.common import write_csv
from src.modeling.common import (
    ModelArtifact,
    append_markdown_section,
    evaluate_classifier,
    infer_feature_columns,
    metrics_to_rows,
    read_model_dataset,
    save_model_artifact,
    split_dataset,
)
from src.utils.paths import PROJECT_ROOT, ensure_directory


def train_logistic(train: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    """Train Logistic Regression with median imputation and scaling."""
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(train[feature_columns], train["label"].astype(int))
    return model


def train_random_forest(train: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    """Train Random Forest baseline."""
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=20,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[feature_columns], train["label"].astype(int))
    return model


def feature_importance_rows(model_name: str, estimator: Pipeline, feature_columns: list[str]) -> list[dict[str, str | float]]:
    """Extract feature importance rows for baseline models."""
    classifier = estimator.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        values = abs(classifier.coef_[0])
    else:
        values = [0.0] * len(feature_columns)
    return [
        {"model": model_name, "feature": feature, "importance": float(importance)}
        for feature, importance in zip(feature_columns, values)
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Train Logistic Regression and Random Forest baselines.")
    parser.add_argument("--dataset", default="data/model/model_dataset.parquet")
    parser.add_argument("--model-dir", default="models")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory(args.model_dir)
    ensure_directory("reports")

    dataset = read_model_dataset(args.dataset)
    feature_columns = infer_feature_columns(dataset)
    train, validation, test = split_dataset(dataset)
    (PROJECT_ROOT / "reports" / "model_report.md").write_text("# Model Report\n\n", encoding="utf-8")

    models = {
        "logistic_regression": train_logistic(train, feature_columns),
        "random_forest": train_random_forest(train, feature_columns),
    }

    metric_rows: list[dict[str, str | float]] = []
    importance_rows: list[dict[str, str | float]] = []
    for model_name, estimator in models.items():
        split_metrics = {
            "train": evaluate_classifier(estimator, train, feature_columns),
            "validation": evaluate_classifier(estimator, validation, feature_columns),
            "test": evaluate_classifier(estimator, test, feature_columns),
        }
        artifact = ModelArtifact(
            model_name=model_name,
            estimator=estimator,
            feature_columns=feature_columns,
            label_column="label",
            metrics=split_metrics,
        )
        artifact_path = save_model_artifact(artifact, Path(args.model_dir) / f"{model_name.replace('_regression', '')}_model.pkl")
        print(f"model saved: {artifact_path}")
        for split_name, metrics in split_metrics.items():
            metric_rows.extend(metrics_to_rows(model_name, split_name, metrics))
        importance_rows.extend(feature_importance_rows(model_name, estimator, feature_columns))

    metrics_df = pd.DataFrame(metric_rows)
    importance_df = pd.DataFrame(importance_rows)
    metrics_path = write_csv(metrics_df, PROJECT_ROOT / "reports" / "model_metrics.csv")
    importance_path = write_csv(importance_df, PROJECT_ROOT / "reports" / "feature_importance.csv")
    report_path = append_markdown_section(
        "reports/model_report.md",
        "Baseline Models",
        metrics_df.pivot_table(index=["model", "split"], columns="metric", values="value").reset_index().to_markdown(index=False),
    )
    print(f"model metrics saved: {metrics_path}")
    print(f"feature importance saved: {importance_path}")
    print(f"model report updated: {report_path}")


if __name__ == "__main__":
    main()
