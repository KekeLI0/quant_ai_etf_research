"""Run transaction cost and slippage sensitivity experiments."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from src.backtest.run_backtest import read_clean_panel, read_predictions, run_rotation_backtest
from src.data_collector.common import write_csv
from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


def write_cost_report(matrix: pd.DataFrame, output_path: str | Path) -> Path:
    """Write markdown cost sensitivity report."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    ensure_directory(path.parent)
    preview = matrix.sort_values("net_cumulative_return", ascending=False).head(20)
    path.write_text("# Cost Sensitivity Report\n\n" + preview.to_markdown(index=False) + "\n", encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Run cost sensitivity matrix.")
    parser.add_argument("--prices", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--predictions", default="data/predictions/prediction_panel.parquet")
    parser.add_argument("--model", default="lightgbm")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("reports")

    configs = load_project_configs()
    strategy = configs["strategy"]
    commissions = strategy["cost_sensitivity"]["commission"]
    slippages = strategy["cost_sensitivity"]["slippage"]
    top_ks = strategy["backtest"]["top_k"]
    rebalance_freqs = strategy["backtest"]["rebalance_freq"]

    clean_panel = read_clean_panel(args.prices)
    predictions = read_predictions(args.predictions, model=args.model, split=args.split)
    rows = []
    for commission, slippage, top_k, rebalance_freq in product(commissions, slippages, top_ks, rebalance_freqs):
        equity_curve, trade_records, metrics = run_rotation_backtest(
            clean_panel=clean_panel,
            predictions=predictions,
            top_k=int(top_k),
            rebalance_freq=str(rebalance_freq),
            commission=float(commission),
            slippage=float(slippage),
            initial_cash=args.initial_cash,
        )
        row = {
            "model": args.model,
            "commission": commission,
            "slippage": slippage,
            "top_k": top_k,
            "rebalance_freq": rebalance_freq,
            "trade_count": len(trade_records),
        }
        row.update(metrics)
        rows.append(row)

    matrix = pd.DataFrame(rows)
    matrix["cost_drag"] = matrix["gross_cumulative_return"] - matrix["net_cumulative_return"]
    matrix_path = write_csv(matrix, PROJECT_ROOT / "reports/cost_sensitivity_matrix.csv")
    report_path = write_cost_report(matrix, "reports/cost_sensitivity_report.md")
    print(f"cost sensitivity matrix saved: {matrix_path}")
    print(f"cost sensitivity report saved: {report_path}")
    print(f"runs: {len(matrix)}")


if __name__ == "__main__":
    main()
