"""Run the live market snapshot, signal, and paper-trading loop."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data_collector.code_mapper import load_universe, normalize_code
from src.data_collector.fetch_realtime_snapshot import collect_once
from src.modeling.score_live_signals import score_latest_live_signals
from src.paper_trading.portfolio_state import (
    append_csv_rows,
    load_state,
    mark_to_market,
    rebalance_portfolio,
    record_daily_pnl,
    save_state,
)
from src.paper_trading.run_paper_trading import build_paper_report
from src.paper_trading.signal_engine import read_latest_quotes
from src.utils.config import load_project_configs
from src.utils.date_utils import CN_TZ, is_a_share_trading_time
from src.utils.logger import get_logger
from src.utils.paths import PROJECT_ROOT, ensure_directory


LOGGER = get_logger(__name__)


def today_text() -> str:
    """Return current China date text."""
    return datetime.now(CN_TZ).date().isoformat()


def parse_codes(codes: str | None) -> list[str]:
    """Parse comma-separated codes or load the enabled universe."""
    if not codes:
        return [item.code for item in load_universe(enabled_only=True)]
    return [normalize_code(code.strip()) for code in codes.split(",") if code.strip()]


def should_rebalance_today(state: dict, rebalance_every_loop: bool, rebalance_on_start: bool) -> bool:
    """Decide whether the live loop should rebalance this iteration."""
    if rebalance_every_loop:
        return True
    current_date = today_text()
    if state.get("last_rebalance_date") != current_date:
        return rebalance_on_start
    return False


def run_one_iteration(args: argparse.Namespace, codes: list[str]) -> None:
    """Run one live-loop iteration."""
    output_dir = ensure_directory(PROJECT_ROOT / Path(args.realtime_output_dir))
    if not args.skip_fetch:
        collect_once(codes=codes, output_dir=output_dir)

    signals = score_latest_live_signals(
        factor_path=args.factor_path,
        quotes_path=args.quotes_path,
        output_path=args.signals_output,
        history_path=args.signal_history,
        model=args.model,
        top_k=args.top_k,
        append_history=True,
    )
    quotes = read_latest_quotes(args.quotes_path)
    state = load_state(initial_cash=args.initial_cash, reset=args.reset)
    state = mark_to_market(state, quotes)

    do_rebalance = should_rebalance_today(
        state=state,
        rebalance_every_loop=args.rebalance_every_loop,
        rebalance_on_start=args.rebalance_on_start,
    )

    orders = []
    trades = []
    if do_rebalance:
        state, orders, trades = rebalance_portfolio(
            state=state,
            signals=signals.loc[signals["model"].eq(args.model)].copy() if args.model != "all" else signals,
            quotes=quotes,
            initial_cash=args.initial_cash,
            max_weight_per_asset=args.max_weight_per_asset,
            commission=args.commission,
            slippage=args.slippage,
        )
        state["last_rebalance_date"] = today_text()
        latest_feature_date = pd.to_datetime(signals["feature_date"]).max().strftime("%Y-%m-%d")
        state["last_signal_feature_date"] = latest_feature_date
        if orders:
            append_csv_rows(orders, "data/paper_trading/orders.csv")
        if trades:
            append_csv_rows(trades, "data/paper_trading/trades.csv")

    state_path = save_state(state)
    pnl_path = record_daily_pnl(state)
    build_paper_report(state)

    print(
        "live iteration ok: "
        f"rebalance={do_rebalance} "
        f"orders={len(orders)} trades={len(trades)} "
        f"total_asset={state['total_asset']:.2f} "
        f"state={state_path} pnl={pnl_path}"
    )


def run_loop(args: argparse.Namespace) -> None:
    """Run the live loop until interrupted."""
    codes = parse_codes(args.codes)
    print(
        "starting live ETF system; "
        f"interval_minutes={args.interval_minutes}; "
        f"model={args.model}; top_k={args.top_k}; "
        "press Ctrl+C to stop"
    )

    while True:
        if args.allow_outside_hours or is_a_share_trading_time():
            try:
                run_one_iteration(args, codes)
            except Exception as exc:  # noqa: BLE001 - live loop should keep running
                LOGGER.warning(f"Live iteration failed: {exc}")
                print(f"live iteration failed: {exc}")
        else:
            LOGGER.info("Outside A-share trading hours. Live loop is waiting.")
            print("outside A-share trading hours; waiting...")

        if args.once:
            break
        time.sleep(args.interval_minutes * 60)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    realtime = configs["data_source"].get("realtime_snapshot", {})
    paper = configs["strategy"]["paper_trading"]

    parser = argparse.ArgumentParser(description="Run live snapshot, signal, and paper-trading loop.")
    parser.add_argument("--once", action="store_true", help="Run one iteration and exit.")
    parser.add_argument("--skip-fetch", action="store_true", help="Use existing latest_quotes.csv instead of fetching a new snapshot.")
    parser.add_argument("--allow-outside-hours", action="store_true", help="Run outside regular A-share trading sessions.")
    parser.add_argument("--codes", default=None, help="Comma-separated ETF codes. Defaults to enabled universe.")
    parser.add_argument("--interval-minutes", type=int, default=int(realtime.get("interval_minutes", 5)))
    parser.add_argument("--realtime-output-dir", default=realtime.get("output_dir", "data/realtime"))
    parser.add_argument("--factor-path", default="data/features/factor_panel.parquet")
    parser.add_argument("--quotes-path", default="data/realtime/latest_quotes.csv")
    parser.add_argument("--signals-output", default="data/realtime/latest_signals.csv")
    parser.add_argument("--signal-history", default="data/realtime/signal_history.csv")
    parser.add_argument("--model", default="lightgbm", choices=["rule_baseline", "logistic_regression", "random_forest", "lightgbm"])
    parser.add_argument("--top-k", type=int, default=int(paper.get("top_k", 5)))
    parser.add_argument("--initial-cash", type=float, default=float(paper.get("initial_cash", 1_000_000)))
    parser.add_argument("--max-weight-per-asset", type=float, default=float(paper.get("max_weight_per_asset", 0.25)))
    parser.add_argument("--commission", type=float, default=float(paper.get("commission", 0.0003)))
    parser.add_argument("--slippage", type=float, default=float(paper.get("slippage", 0.0005)))
    parser.add_argument("--reset", action="store_true", help="Reset portfolio before this process starts.")
    parser.add_argument("--rebalance-on-start", action="store_true", default=True, help="Rebalance once per trading day when the loop starts.")
    parser.add_argument("--no-rebalance-on-start", action="store_false", dest="rebalance_on_start")
    parser.add_argument("--rebalance-every-loop", action="store_true", help="Rebalance at every snapshot. Useful only for experiments.")
    return parser


def main() -> None:
    """CLI entrypoint."""
    ensure_directory("data/realtime")
    ensure_directory("data/paper_trading")
    ensure_directory("reports")
    args = build_arg_parser().parse_args()
    run_loop(args)


if __name__ == "__main__":
    main()
