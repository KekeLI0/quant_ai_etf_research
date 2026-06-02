"""Score the latest unlabeled factor rows for live ETF rotation signals."""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_csv
from src.modeling.common import load_model_artifact
from src.modeling.predict import MODEL_FILES, score_rule_baseline
from src.utils.date_utils import CN_TZ
from src.utils.paths import PROJECT_ROOT, ensure_directory


def now_text() -> str:
    """Return current China timestamp text."""
    return datetime.now(CN_TZ).isoformat(timespec="seconds")


def read_factor_panel(path: str | Path = "data/features/factor_panel.parquet") -> pd.DataFrame:
    """Read the factor panel used for live scoring."""
    factor_path = Path(path)
    if not factor_path.is_absolute():
        factor_path = PROJECT_ROOT / factor_path
    if not factor_path.exists():
        raise FileNotFoundError(
            f"Factor panel not found: {factor_path}. Run `python -m src.feature_engineering.build_factors` first."
        )
    factors = pd.read_parquet(factor_path)
    factors["datetime"] = pd.to_datetime(factors["datetime"]).dt.normalize()
    return factors.sort_values(["datetime", "code"]).reset_index(drop=True)


def read_latest_quotes(path: str | Path = "data/realtime/latest_quotes.csv") -> pd.DataFrame | None:
    """Read latest quotes if they are available."""
    quote_path = Path(path)
    if not quote_path.is_absolute():
        quote_path = PROJECT_ROOT / quote_path
    if not quote_path.exists():
        return None
    quotes = pd.read_csv(quote_path)
    if "code" not in quotes.columns:
        return None
    return quotes


def latest_factor_rows(factors: pd.DataFrame, asof_date: str | None = None) -> pd.DataFrame:
    """Select the latest factor rows, without requiring future labels."""
    if asof_date:
        target_date = pd.to_datetime(asof_date).normalize()
        latest = factors.loc[factors["datetime"].eq(target_date)].copy()
        if latest.empty:
            raise ValueError(f"No factor rows found for asof_date={asof_date}.")
        return latest

    latest_date = factors["datetime"].max()
    return factors.loc[factors["datetime"].eq(latest_date)].copy()


def score_model_rows(latest: pd.DataFrame, model: str) -> pd.DataFrame:
    """Score latest factor rows for one model."""
    base_columns = ["datetime", "code", "name", "category", "close", "volume", "amount"]
    available_base = [column for column in base_columns if column in latest.columns]
    frame = latest[available_base].copy()
    frame["model"] = model

    if model == "rule_baseline":
        frame["score"] = score_rule_baseline(latest)
        return frame

    if model not in MODEL_FILES:
        raise ValueError(f"Unsupported model={model}. Choose from rule_baseline, {', '.join(MODEL_FILES)}.")

    artifact_path = PROJECT_ROOT / MODEL_FILES[model]
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}. Train the model first.")
    artifact = load_model_artifact(artifact_path)

    missing = [column for column in artifact.feature_columns if column not in latest.columns]
    if missing:
        raise ValueError(f"Latest factor rows are missing model features: {missing}")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        frame["score"] = artifact.estimator.predict_proba(latest[artifact.feature_columns])[:, 1]
    return frame


def build_live_signal_table(
    latest: pd.DataFrame,
    quotes: pd.DataFrame | None,
    model: str,
    top_k: int,
) -> pd.DataFrame:
    """Build a ranked live signal table from latest factor rows."""
    models = ["rule_baseline", *MODEL_FILES.keys()] if model == "all" else [model]
    scored = pd.concat([score_model_rows(latest, model_name) for model_name in models], ignore_index=True)
    scored["rank"] = scored.groupby("model")["score"].rank(method="first", ascending=False).astype(int)
    scored["signal"] = scored["rank"].le(top_k).astype(int)
    scored["target_weight"] = scored["signal"] / max(top_k, 1)
    scored["signal_generated_at"] = now_text()
    scored = scored.rename(columns={"datetime": "feature_date"})

    if quotes is not None:
        quote_columns = [
            "code",
            "name",
            "last_price",
            "pct_chg",
            "volume",
            "amount",
            "capture_time",
            "source",
        ]
        available = [column for column in quote_columns if column in quotes.columns]
        scored = scored.merge(quotes[available], on="code", how="left", suffixes=("", "_quote"))
        if "name_quote" in scored.columns:
            scored["name"] = scored["name"].fillna(scored["name_quote"])
            scored = scored.drop(columns=["name_quote"])

    scored["reason"] = (
        "最新日线因子日期 "
        + pd.to_datetime(scored["feature_date"]).dt.strftime("%Y-%m-%d")
        + "；模型分数排名第 "
        + scored["rank"].astype(str)
        + "；score="
        + scored["score"].round(4).astype(str)
    )

    preferred = [
        "signal_generated_at",
        "feature_date",
        "capture_time",
        "code",
        "name",
        "category",
        "model",
        "score",
        "rank",
        "signal",
        "target_weight",
        "close",
        "last_price",
        "pct_chg",
        "volume",
        "amount",
        "source",
        "reason",
    ]
    columns = [column for column in preferred if column in scored.columns]
    extras = [column for column in scored.columns if column not in columns]
    return scored[columns + extras].sort_values(["model", "rank"]).reset_index(drop=True)


def append_signal_history(signals: pd.DataFrame, path: str | Path = "data/realtime/signal_history.csv") -> Path:
    """Append live signals to a history csv for later realized-performance checks."""
    history_path = Path(path)
    if not history_path.is_absolute():
        history_path = PROJECT_ROOT / history_path
    ensure_directory(history_path.parent)
    if history_path.exists():
        existing = pd.read_csv(history_path)
        signals = pd.concat([existing, signals], ignore_index=True)
    return write_csv(signals, history_path)


def score_latest_live_signals(
    factor_path: str | Path = "data/features/factor_panel.parquet",
    quotes_path: str | Path = "data/realtime/latest_quotes.csv",
    output_path: str | Path = "data/realtime/latest_signals.csv",
    history_path: str | Path = "data/realtime/signal_history.csv",
    model: str = "lightgbm",
    top_k: int = 5,
    asof_date: str | None = None,
    append_history: bool = True,
) -> pd.DataFrame:
    """Score latest factor rows and persist live signal files."""
    ensure_directory("data/realtime")
    factors = read_factor_panel(factor_path)
    latest = latest_factor_rows(factors, asof_date=asof_date)
    quotes = read_latest_quotes(quotes_path)
    signals = build_live_signal_table(latest=latest, quotes=quotes, model=model, top_k=top_k)

    output = Path(output_path)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    write_csv(signals, output)
    if append_history:
        append_signal_history(signals, history_path)
    return signals


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Score latest unlabeled factors for live ETF signals.")
    parser.add_argument("--factor-path", default="data/features/factor_panel.parquet")
    parser.add_argument("--quotes-path", default="data/realtime/latest_quotes.csv")
    parser.add_argument("--output", default="data/realtime/latest_signals.csv")
    parser.add_argument("--history", default="data/realtime/signal_history.csv")
    parser.add_argument("--model", default="lightgbm", choices=["rule_baseline", "logistic_regression", "random_forest", "lightgbm", "all"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--asof-date", default=None, help="Optional YYYY-MM-DD factor date. Defaults to latest.")
    parser.add_argument("--no-history", action="store_true", help="Do not append to signal history.")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    signals = score_latest_live_signals(
        factor_path=args.factor_path,
        quotes_path=args.quotes_path,
        output_path=args.output,
        history_path=args.history,
        model=args.model,
        top_k=args.top_k,
        asof_date=args.asof_date,
        append_history=not args.no_history,
    )
    feature_date = pd.to_datetime(signals["feature_date"]).max().strftime("%Y-%m-%d")
    print(f"latest live signals saved: {PROJECT_ROOT / args.output}")
    print(f"signal history updated: {not args.no_history}")
    print(f"feature date: {feature_date}")
    print(f"rows: {len(signals)}")


if __name__ == "__main__":
    main()
