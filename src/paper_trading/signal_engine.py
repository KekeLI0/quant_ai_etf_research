"""Build latest paper-trading signals from prediction scores and quotes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_collector.common import write_csv
from src.utils.paths import PROJECT_ROOT, ensure_directory


def read_latest_predictions(path: str | Path = "data/predictions/prediction_panel.parquet", model: str = "lightgbm") -> pd.DataFrame:
    """Read latest prediction rows for one model."""
    pred_path = Path(path)
    if not pred_path.is_absolute():
        pred_path = PROJECT_ROOT / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction panel not found: {pred_path}")
    predictions = pd.read_parquet(pred_path)
    predictions["datetime"] = pd.to_datetime(predictions["datetime"]).dt.normalize()
    selected = predictions.loc[predictions["model"].eq(model)].copy()
    if selected.empty:
        raise ValueError(f"No prediction rows found for model={model}.")
    latest_date = selected["datetime"].max()
    return selected.loc[selected["datetime"].eq(latest_date)].copy()


def read_latest_quotes(path: str | Path = "data/realtime/latest_quotes.csv") -> pd.DataFrame:
    """Read latest realtime quotes."""
    quote_path = Path(path)
    if not quote_path.is_absolute():
        quote_path = PROJECT_ROOT / quote_path
    if not quote_path.exists():
        raise FileNotFoundError(
            f"Latest quotes not found: {quote_path}. Run `python -m src.data_collector.fetch_realtime_snapshot --once` first."
        )
    return pd.read_csv(quote_path)


def build_latest_signals(
    predictions: pd.DataFrame,
    quotes: pd.DataFrame,
    top_k: int = 5,
    model: str = "lightgbm",
) -> pd.DataFrame:
    """Build latest Top-K signal table."""
    quote_cols = ["code", "name", "last_price", "pct_chg", "volume", "amount", "capture_time", "source"]
    available_quote_cols = [column for column in quote_cols if column in quotes.columns]
    signals = predictions.merge(quotes[available_quote_cols], on="code", how="left", suffixes=("", "_quote"))
    if "name_quote" in signals.columns:
        signals["name"] = signals["name"].fillna(signals["name_quote"])
        signals = signals.drop(columns=["name_quote"])
    signals["rank"] = signals["score"].rank(method="first", ascending=False).astype(int)
    signals["signal"] = signals["rank"].le(top_k).astype(int)
    signals["target_weight"] = signals["signal"] / max(min(top_k, int(signals["signal"].sum())), 1)
    signals["model"] = model
    signals["reason"] = (
        "模型分数排名第 "
        + signals["rank"].astype(str)
        + "；score="
        + signals["score"].round(4).astype(str)
        + "；Top-K="
        + str(top_k)
    )
    columns = [
        "datetime",
        "capture_time",
        "code",
        "name",
        "model",
        "score",
        "rank",
        "signal",
        "target_weight",
        "last_price",
        "pct_chg",
        "volume",
        "amount",
        "reason",
    ]
    available = [column for column in columns if column in signals.columns]
    return signals[available].sort_values("rank").reset_index(drop=True)


def generate_latest_signals(
    model: str = "lightgbm",
    top_k: int = 5,
    predictions_path: str | Path = "data/predictions/prediction_panel.parquet",
    quotes_path: str | Path = "data/realtime/latest_quotes.csv",
    output_path: str | Path = "data/realtime/latest_signals.csv",
) -> pd.DataFrame:
    """Generate and save latest signal csv."""
    ensure_directory("data/realtime")
    predictions = read_latest_predictions(predictions_path, model=model)
    quotes = read_latest_quotes(quotes_path)
    signals = build_latest_signals(predictions=predictions, quotes=quotes, top_k=top_k, model=model)
    write_csv(signals, PROJECT_ROOT / output_path)
    return signals
