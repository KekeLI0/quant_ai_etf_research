"""Train LightGBM classifier for ETF outperformance prediction."""

from __future__ import annotations

import argparse

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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


def train_lightgbm(train: pd.DataFrame, validation: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    """Train a CPU LightGBM classifier."""
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                LGBMClassifier(
                    objective="binary",
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=15,
                    max_depth=5,
                    min_child_samples=30,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42,
                    n_jobs=4,
                    verbose=-1,
                ),
            ),
        ]
    )
    model.fit(train[feature_columns], train["label"].astype(int))
    return model


def feature_importance_rows(estimator: Pipeline, feature_columns: list[str]) -> list[dict[str, str | float]]:
    """Extract LightGBM feature importance."""
    classifier = estimator.named_steps["classifier"]
    return [
        {"model": "lightgbm", "feature": feature, "importance": float(importance)}
        for feature, importance in zip(feature_columns, classifier.feature_importances_)
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Train LightGBM classifier.")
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

    estimator = train_lightgbm(train, validation, feature_columns)
    split_metrics = {
        "train": evaluate_classifier(estimator, train, feature_columns),
        "validation": evaluate_classifier(estimator, validation, feature_columns),
        "test": evaluate_classifier(estimator, test, feature_columns),
    }
    artifact = ModelArtifact(
        model_name="lightgbm",
        estimator=estimator,
        feature_columns=feature_columns,
        label_column="label",
        metrics=split_metrics,
    )
    artifact_path = save_model_artifact(artifact, "models/lightgbm_model.pkl")

    metric_rows: list[dict[str, str | float]] = []
    for split_name, metrics in split_metrics.items():
        metric_rows.extend(metrics_to_rows("lightgbm", split_name, metrics))
    metrics_df = pd.DataFrame(metric_rows)
    importance_df = pd.DataFrame(feature_importance_rows(estimator, feature_columns))

    metrics_path = PROJECT_ROOT / "reports" / "model_metrics.csv"
    if metrics_path.exists():
        existing = pd.read_csv(metrics_path)
        metrics_df = pd.concat([existing.loc[existing["model"].ne("lightgbm")], metrics_df], ignore_index=True)
    write_csv(metrics_df, metrics_path)

    importance_path = PROJECT_ROOT / "reports" / "feature_importance.csv"
    if importance_path.exists():
        existing_importance = pd.read_csv(importance_path)
        importance_df = pd.concat(
            [existing_importance.loc[existing_importance["model"].ne("lightgbm")], importance_df],
            ignore_index=True,
        )
    write_csv(importance_df, importance_path)

    report_path = append_markdown_section(
        "reports/model_report.md",
        "LightGBM",
        pd.DataFrame(metric_rows).pivot_table(index=["model", "split"], columns="metric", values="value").reset_index().to_markdown(index=False),
    )
    print(f"model saved: {artifact_path}")
    print(f"model metrics saved: {metrics_path}")
    print(f"feature importance saved: {importance_path}")
    print(f"model report updated: {report_path}")


if __name__ == "__main__":
    main()
