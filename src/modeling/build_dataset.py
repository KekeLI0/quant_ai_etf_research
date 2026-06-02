"""Build model dataset by joining factor and label panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_csv, write_parquet
from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


DEFAULT_LABEL = "label_outperform"


def read_panel(path: str | Path, name: str) -> pd.DataFrame:
    """Read a parquet panel and normalize datetime."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(f"{name} not found: {panel_path}")
    frame = pd.read_parquet(panel_path)
    frame["datetime"] = pd.to_datetime(frame["datetime"]).dt.normalize()
    return frame


def assign_time_split(dataset: pd.DataFrame) -> pd.DataFrame:
    """Assign train/validation/test split without random shuffling."""
    configs = load_project_configs()
    modeling_config = configs["strategy"].get("modeling", {})
    fixed = modeling_config.get("fixed_split", {})

    result = dataset.copy()
    dates = pd.DatetimeIndex(sorted(result["datetime"].dropna().unique()))
    if len(dates) < 10:
        raise ValueError("Not enough unique dates to build a time-based model dataset.")

    train_end = pd.Timestamp(fixed.get("train_end", "2023-12-31"))
    validation_start = pd.Timestamp(fixed.get("validation_start", "2024-01-01"))
    validation_end = pd.Timestamp(fixed.get("validation_end", "2024-12-31"))
    test_start = pd.Timestamp(fixed.get("test_start", "2025-01-01"))

    fixed_has_all_splits = (
        result["datetime"].le(train_end).any()
        and result["datetime"].between(validation_start, validation_end).any()
        and result["datetime"].ge(test_start).any()
    )

    result["split"] = ""
    if fixed_has_all_splits:
        result.loc[result["datetime"].le(train_end), "split"] = "train"
        result.loc[result["datetime"].between(validation_start, validation_end), "split"] = "validation"
        result.loc[result["datetime"].ge(test_start), "split"] = "test"
    else:
        train_idx = max(1, int(len(dates) * 0.60))
        validation_idx = max(train_idx + 1, int(len(dates) * 0.80))
        train_dates = set(dates[:train_idx])
        validation_dates = set(dates[train_idx:validation_idx])
        test_dates = set(dates[validation_idx:])
        result.loc[result["datetime"].isin(train_dates), "split"] = "train"
        result.loc[result["datetime"].isin(validation_dates), "split"] = "validation"
        result.loc[result["datetime"].isin(test_dates), "split"] = "test"

    result = result.loc[result["split"].isin(["train", "validation", "test"])].copy()
    return result


def build_model_dataset(features: pd.DataFrame, labels: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Join factor and label panels and filter usable rows."""
    label_columns = [
        "datetime",
        "code",
        "future_return_1d",
        "benchmark_future_return_1d",
        "future_excess_return_1d",
        "label_outperform",
        "future_return_5d",
        "future_excess_return_5d",
        "label_outperform_5d",
    ]
    labels_small = labels[[column for column in label_columns if column in labels.columns]]
    dataset = features.merge(labels_small, on=["datetime", "code"], how="inner")
    dataset = dataset.dropna(subset=[label_col]).copy()

    feature_candidates = [
        column
        for column in dataset.columns
        if column
        not in {
            "datetime",
            "code",
            "name",
            "category",
            "close",
            "volume",
            "amount",
            "future_return_1d",
            "benchmark_future_return_1d",
            "future_excess_return_1d",
            "label_outperform",
            "future_return_5d",
            "future_excess_return_5d",
            "label_outperform_5d",
        }
        and pd.api.types.is_numeric_dtype(dataset[column])
    ]

    dataset[feature_candidates] = dataset[feature_candidates].replace([float("inf"), float("-inf")], pd.NA)
    dataset = dataset.dropna(subset=feature_candidates, how="all").copy()
    dataset["label"] = dataset[label_col].astype(int)
    dataset["feature_set"] = ",".join(feature_candidates)
    dataset = assign_time_split(dataset)
    return dataset.sort_values(["datetime", "code"]).reset_index(drop=True)


def build_dataset_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Summarize model dataset split counts."""
    summary = dataset.groupby("split").agg(
        rows=("code", "size"),
        code_count=("code", "nunique"),
        start_date=("datetime", "min"),
        end_date=("datetime", "max"),
        positive_rate=("label", "mean"),
    ).reset_index()
    summary["start_date"] = pd.to_datetime(summary["start_date"]).dt.strftime("%Y-%m-%d")
    summary["end_date"] = pd.to_datetime(summary["end_date"]).dt.strftime("%Y-%m-%d")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Build ETF model dataset.")
    parser.add_argument("--features", default="data/features/factor_panel.parquet")
    parser.add_argument("--labels", default="data/labels/label_panel.parquet")
    parser.add_argument("--output", default="data/model/model_dataset.parquet")
    parser.add_argument("--label-col", default=DEFAULT_LABEL)
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/model")

    features = read_panel(args.features, "factor panel")
    labels = read_panel(args.labels, "label panel")
    dataset = build_model_dataset(features, labels, label_col=args.label_col)
    summary = build_dataset_summary(dataset)

    output_path = write_parquet(dataset, PROJECT_ROOT / args.output)
    summary_path = write_csv(summary, PROJECT_ROOT / "data" / "model" / "model_dataset_summary.csv")
    print(f"model dataset saved: {output_path}")
    print(f"model dataset summary saved: {summary_path}")
    print(f"rows: {len(dataset)}")
    print(f"splits: {','.join(summary['split'].tolist())}")


if __name__ == "__main__":
    main()
