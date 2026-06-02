"""Run one paper-trading update without any real brokerage connection."""

from __future__ import annotations

import argparse

import pandas as pd

from src.paper_trading.portfolio_state import (
    append_csv_rows,
    load_state,
    rebalance_portfolio,
    record_daily_pnl,
    save_state,
)
from src.paper_trading.signal_engine import generate_latest_signals, read_latest_quotes
from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


def build_paper_report(state: dict, output_path: str = "reports/paper_trading_report.md") -> None:
    """Write a compact paper trading report."""
    path = PROJECT_ROOT / output_path
    ensure_directory(path.parent)
    positions = pd.DataFrame.from_dict(state.get("positions", {}), orient="index").reset_index().rename(columns={"index": "code"})
    lines = [
        "# Paper Trading Report",
        "",
        f"- Cash: {state['cash']:.2f}",
        f"- Total asset: {state['total_asset']:.2f}",
        f"- Cumulative return: {state['cumulative_return']:.4f}",
        f"- Max drawdown: {state['max_drawdown']:.4f}",
        "",
        "## Positions",
        "",
        positions.to_markdown(index=False) if not positions.empty else "No positions.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    paper = configs["strategy"]["paper_trading"]
    parser = argparse.ArgumentParser(description="Run paper trading once.")
    parser.add_argument("--once", action="store_true", help="Run one update and exit.")
    parser.add_argument("--reset", action="store_true", help="Reset paper portfolio before update.")
    parser.add_argument("--rebalance-now", action="store_true", help="Force rebalance now.")
    parser.add_argument("--model", default="lightgbm")
    parser.add_argument("--top-k", type=int, default=int(paper.get("top_k", 5)))
    parser.add_argument("--initial-cash", type=float, default=float(paper.get("initial_cash", 1_000_000)))
    parser.add_argument("--max-weight-per-asset", type=float, default=float(paper.get("max_weight_per_asset", 0.25)))
    parser.add_argument("--commission", type=float, default=float(paper.get("commission", 0.0003)))
    parser.add_argument("--slippage", type=float, default=float(paper.get("slippage", 0.0005)))
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/paper_trading")
    ensure_directory("reports")

    signals = generate_latest_signals(model=args.model, top_k=args.top_k)
    quotes = read_latest_quotes()
    state = load_state(initial_cash=args.initial_cash, reset=args.reset)

    should_rebalance = args.rebalance_now or args.once or args.reset
    orders = []
    trades = []
    if should_rebalance:
        state, orders, trades = rebalance_portfolio(
            state=state,
            signals=signals,
            quotes=quotes,
            initial_cash=args.initial_cash,
            max_weight_per_asset=args.max_weight_per_asset,
            commission=args.commission,
            slippage=args.slippage,
        )
        if orders:
            append_csv_rows(orders, "data/paper_trading/orders.csv")
        if trades:
            append_csv_rows(trades, "data/paper_trading/trades.csv")

    state_path = save_state(state)
    pnl_path = record_daily_pnl(state)
    build_paper_report(state)

    print(f"latest signals saved: {PROJECT_ROOT / 'data/realtime/latest_signals.csv'}")
    print(f"portfolio state saved: {state_path}")
    print(f"daily pnl saved: {pnl_path}")
    print(f"orders: {len(orders)}")
    print(f"trades: {len(trades)}")
    print(f"total asset: {state['total_asset']:.2f}")


if __name__ == "__main__":
    main()
