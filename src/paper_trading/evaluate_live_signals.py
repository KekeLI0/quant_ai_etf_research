"""Compare stored live signals with later realized daily returns."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_csv
from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


def read_signal_history(path: str | Path) -> pd.DataFrame:
    """Read live signal history."""
    signal_path = Path(path)
    if not signal_path.is_absolute():
        signal_path = PROJECT_ROOT / signal_path
    if not signal_path.exists():
        raise FileNotFoundError(
            f"Live signal history not found: {signal_path}. Run `python -m src.paper_trading.live_loop` first."
        )
    signals = pd.read_csv(signal_path)
    signals["feature_date"] = pd.to_datetime(signals["feature_date"], errors="coerce", format="mixed").dt.normalize()
    if signals["feature_date"].isna().any():
        bad_count = int(signals["feature_date"].isna().sum())
        raise ValueError(f"Live signal history contains {bad_count} rows with unparseable feature_date.")
    signals["signal_generated_at"] = pd.to_datetime(signals["signal_generated_at"], errors="coerce")
    return signals


def read_clean_panel(path: str | Path) -> pd.DataFrame:
    """Read clean daily panel and calculate one-day future returns."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Clean daily panel not found: {panel_path}. Run daily refresh after close before evaluating."
        )
    panel = pd.read_parquet(panel_path)
    panel["datetime"] = pd.to_datetime(panel["datetime"]).dt.normalize()
    panel = panel.sort_values(["code", "datetime"]).reset_index(drop=True)
    panel["next_datetime"] = panel.groupby("code")["datetime"].shift(-1)
    panel["future_return_1d"] = panel.groupby("code")["close"].shift(-1) / panel["close"] - 1.0
    return panel


def build_realized_panel(signals: pd.DataFrame, clean_panel: pd.DataFrame, benchmark_code: str) -> pd.DataFrame:
    """Join live signals to realized next-day returns."""
    latest_per_signal = (
        signals.sort_values("signal_generated_at")
        .drop_duplicates(["feature_date", "code", "model"], keep="last")
        .copy()
    )
    returns = clean_panel[["datetime", "next_datetime", "code", "future_return_1d"]].copy()
    benchmark = returns.loc[returns["code"].eq(benchmark_code), ["datetime", "future_return_1d"]].rename(
        columns={"future_return_1d": "benchmark_future_return_1d"}
    )
    if benchmark.empty:
        benchmark = (
            returns.groupby("datetime")["future_return_1d"]
            .mean()
            .reset_index()
            .rename(columns={"future_return_1d": "benchmark_future_return_1d"})
        )

    realized = latest_per_signal.merge(
        returns,
        left_on=["feature_date", "code"],
        right_on=["datetime", "code"],
        how="left",
    ).merge(benchmark, left_on="feature_date", right_on="datetime", how="left", suffixes=("", "_benchmark"))
    realized = realized.drop(columns=[column for column in ["datetime", "datetime_benchmark"] if column in realized.columns])
    realized["future_excess_return_1d"] = realized["future_return_1d"] - realized["benchmark_future_return_1d"]
    realized["realized_outperform"] = realized["future_excess_return_1d"] > 0
    return realized.sort_values(["feature_date", "model", "rank"]).reset_index(drop=True)


def summarize_realized(realized: pd.DataFrame) -> pd.DataFrame:
    """Summarize realized Top-K signal performance."""
    evaluable = realized.loc[realized["signal"].eq(1) & realized["future_return_1d"].notna()].copy()
    if evaluable.empty:
        return pd.DataFrame()
    summary = (
        evaluable.groupby("model")
        .agg(
            evaluated_signal_days=("feature_date", "nunique"),
            evaluated_rows=("code", "size"),
            mean_next_day_return=("future_return_1d", "mean"),
            mean_next_day_excess_return=("future_excess_return_1d", "mean"),
            hit_rate=("realized_outperform", "mean"),
        )
        .reset_index()
    )
    return summary


def write_report(summary: pd.DataFrame, realized: pd.DataFrame, output_path: str | Path) -> Path:
    """Write realized live signal report."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    ensure_directory(path.parent)

    if summary.empty:
        body = (
            "# Live Signal Realized Report\n\n"
            "No realized next-day returns are available yet. Update historical daily data after a later trading day closes, then run this command again.\n"
        )
    else:
        latest_date = pd.to_datetime(realized["feature_date"]).max().strftime("%Y-%m-%d")
        body = (
            "# Live Signal Realized Report\n\n"
            f"- Latest signal feature date in history: {latest_date}\n"
            f"- Evaluable Top-K rows: {int((realized['signal'].eq(1) & realized['future_return_1d'].notna()).sum())}\n\n"
            "## Summary\n\n"
            + summary.to_markdown(index=False)
            + "\n"
        )
    path.write_text(body, encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    benchmark_code = configs["strategy"]["benchmark"]["code"]
    parser = argparse.ArgumentParser(description="Evaluate stored live signals against realized daily returns.")
    parser.add_argument("--signals", default="data/realtime/signal_history.csv")
    parser.add_argument("--clean-panel", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--benchmark-code", default=benchmark_code)
    parser.add_argument("--realized-output", default="data/paper_trading/live_signal_realized.csv")
    parser.add_argument("--summary-output", default="reports/live_signal_realized_summary.csv")
    parser.add_argument("--report-output", default="reports/live_signal_realized_report.md")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/paper_trading")
    ensure_directory("reports")
    signals = read_signal_history(args.signals)
    clean_panel = read_clean_panel(args.clean_panel)
    realized = build_realized_panel(signals, clean_panel, benchmark_code=args.benchmark_code)
    summary = summarize_realized(realized)

    realized_path = write_csv(realized, PROJECT_ROOT / args.realized_output)
    summary_path = write_csv(summary, PROJECT_ROOT / args.summary_output)
    report_path = write_report(summary, realized, args.report_output)
    print(f"realized live signals saved: {realized_path}")
    print(f"summary saved: {summary_path}")
    print(f"report saved: {report_path}")
    print(f"evaluable rows: {int((realized['signal'].eq(1) & realized['future_return_1d'].notna()).sum())}")


if __name__ == "__main__":
    main()
