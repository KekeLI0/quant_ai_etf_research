"""Generate prediction scores for trained ETF rotation models."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_parquet
from src.modeling.common import infer_feature_columns, load_model_artifact, read_model_dataset
from src.utils.paths import PROJECT_ROOT, ensure_directory


MODEL_FILES = {
    "logistic_regression": "models/logistic_model.pkl",
    "random_forest": "models/random_forest_model.pkl",
    "lightgbm": "models/lightgbm_model.pkl",
}


def score_rule_baseline(dataset: pd.DataFrame) -> pd.Series:
    """Rule baseline score using momentum_score or fallback momentum rank."""
    if "momentum_score" in dataset.columns:
        return dataset["momentum_score"]
    if "ret_5d_rank" in dataset.columns:
        return dataset["ret_5d_rank"]
    return dataset.groupby("datetime")["ret_5d"].rank(pct=True)


def build_long_predictions(dataset: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Build long-format prediction panel."""
    base_columns = [
        "datetime",
        "code",
        "name",
        "category",
        "split",
        "label",
        "future_return_1d",
        "future_excess_return_1d",
    ]
    available_base = [column for column in base_columns if column in dataset.columns]
    outputs = []

    rule = dataset[available_base].copy()
    rule["model"] = "rule_baseline"
    rule["score"] = score_rule_baseline(dataset)
    outputs.append(rule)

    for model_name, path in MODEL_FILES.items():
        artifact_path = PROJECT_ROOT / path
        if not artifact_path.exists():
            continue
        artifact = load_model_artifact(artifact_path)
        frame = dataset[available_base].copy()
        frame["model"] = model_name
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
            frame["score"] = artifact.estimator.predict_proba(dataset[artifact.feature_columns])[:, 1]
        outputs.append(frame)

    if not outputs:
        raise FileNotFoundError("No trained model artifacts found and rule baseline could not be generated.")

    predictions = pd.concat(outputs, ignore_index=True)
    predictions["rank"] = predictions.groupby(["datetime", "model"])["score"].rank(method="first", ascending=False)
    predictions["signal"] = predictions["rank"].le(top_k).astype(int)
    predictions["reason"] = (
        "score_rank="
        + predictions["rank"].astype(int).astype(str)
        + "; top_k="
        + str(top_k)
        + "; model="
        + predictions["model"]
    )
    return predictions.sort_values(["datetime", "model", "rank"]).reset_index(drop=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Generate model prediction panel.")
    parser.add_argument("--dataset", default="data/model/model_dataset.parquet")
    parser.add_argument("--output", default="data/predictions/prediction_panel.parquet")
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/predictions")

    dataset = read_model_dataset(args.dataset)
    feature_columns = infer_feature_columns(dataset)
    if not feature_columns:
        raise ValueError("No feature columns available for prediction.")
    predictions = build_long_predictions(dataset, top_k=args.top_k)
    output_path = write_parquet(predictions, PROJECT_ROOT / args.output)
    latest = predictions.loc[predictions["datetime"].eq(predictions["datetime"].max())].copy()
    latest.to_csv(PROJECT_ROOT / "data" / "predictions" / "latest_prediction_scores.csv", index=False, encoding="utf-8-sig")
    print(f"prediction panel saved: {output_path}")
    print(f"rows: {len(predictions)}")
    print(f"models: {','.join(sorted(predictions['model'].unique()))}")


if __name__ == "__main__":
    main()
