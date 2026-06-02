"""Virtual paper-trading portfolio state management."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_collector.common import write_csv
from src.utils.date_utils import CN_TZ
from src.utils.paths import PROJECT_ROOT, ensure_directory


DEFAULT_STATE_PATH = PROJECT_ROOT / "data/paper_trading/portfolio_state.json"


def now_text() -> str:
    """Return current China timestamp text."""
    return datetime.now(CN_TZ).isoformat(timespec="seconds")


def initial_state(initial_cash: float = 1_000_000) -> dict[str, Any]:
    """Create initial paper portfolio state."""
    return {
        "created_at": now_text(),
        "updated_at": now_text(),
        "initial_cash": float(initial_cash),
        "cash": float(initial_cash),
        "positions": {},
        "total_asset": float(initial_cash),
        "cumulative_return": 0.0,
        "max_drawdown": 0.0,
        "peak_asset": float(initial_cash),
        "status": "active",
    }


def load_state(path: str | Path = DEFAULT_STATE_PATH, initial_cash: float = 1_000_000, reset: bool = False) -> dict[str, Any]:
    """Load portfolio state, creating or resetting when needed."""
    state_path = Path(path)
    if not state_path.is_absolute():
        state_path = PROJECT_ROOT / state_path
    if reset or not state_path.exists():
        state = initial_state(initial_cash=initial_cash)
        save_state(state, state_path)
        return state
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], path: str | Path = DEFAULT_STATE_PATH) -> Path:
    """Save portfolio state json."""
    state_path = Path(path)
    if not state_path.is_absolute():
        state_path = PROJECT_ROOT / state_path
    ensure_directory(state_path.parent)
    state["updated_at"] = now_text()
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state_path


def append_csv_rows(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Append rows to a csv file."""
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    ensure_directory(output_path.parent)
    frame = pd.DataFrame(rows)
    if output_path.exists():
        existing = pd.read_csv(output_path)
        frame = pd.concat([existing, frame], ignore_index=True)
    return write_csv(frame, output_path)


def mark_to_market(state: dict[str, Any], quotes: pd.DataFrame) -> dict[str, Any]:
    """Update position market values from latest quotes."""
    quote_map = quotes.set_index("code")["last_price"].to_dict()
    total_position_value = 0.0
    for code, position in state["positions"].items():
        last_price = float(quote_map.get(code, position.get("last_price", position.get("avg_price", 0.0))))
        shares = float(position.get("shares", 0.0))
        market_value = shares * last_price
        position["last_price"] = last_price
        position["market_value"] = market_value
        total_position_value += market_value
    state["total_asset"] = float(state["cash"] + total_position_value)
    state["peak_asset"] = max(float(state.get("peak_asset", state["initial_cash"])), state["total_asset"])
    state["cumulative_return"] = state["total_asset"] / float(state["initial_cash"]) - 1.0
    drawdown = state["total_asset"] / state["peak_asset"] - 1.0 if state["peak_asset"] else 0.0
    state["max_drawdown"] = min(float(state.get("max_drawdown", 0.0)), drawdown)
    return state


def rebalance_portfolio(
    state: dict[str, Any],
    signals: pd.DataFrame,
    quotes: pd.DataFrame,
    initial_cash: float,
    max_weight_per_asset: float,
    commission: float,
    slippage: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Rebalance virtual portfolio to latest Top-K target weights."""
    state = mark_to_market(state, quotes)
    quote_map = quotes.set_index("code")["last_price"].to_dict()
    selected = signals.loc[signals["signal"].eq(1)].copy()
    if selected.empty:
        return state, [], []

    total_asset = float(state["total_asset"])
    raw_weight = 1.0 / len(selected)
    target_weight = min(raw_weight, max_weight_per_asset)
    target_values = {row.code: total_asset * target_weight for row in selected.itertuples()}

    current_values = {
        code: float(position.get("market_value", 0.0))
        for code, position in state.get("positions", {}).items()
    }
    all_codes = sorted(set(current_values) | set(target_values))
    timestamp = now_text()
    orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    sell_codes = [code for code in all_codes if target_values.get(code, 0.0) < current_values.get(code, 0.0)]
    buy_codes = [code for code in all_codes if target_values.get(code, 0.0) > current_values.get(code, 0.0)]

    for code in sell_codes + buy_codes:
        last_price = float(quote_map.get(code, 0.0))
        if last_price <= 0:
            continue
        current_value = current_values.get(code, 0.0)
        target_value = target_values.get(code, 0.0)
        diff_value = target_value - current_value
        side = "BUY" if diff_value > 0 else "SELL"
        trade_price = last_price * (1.0 + slippage if side == "BUY" else 1.0 - slippage)
        notional = abs(diff_value)
        shares = notional / trade_price if trade_price else 0.0
        fee = notional * commission

        if side == "BUY":
            available_notional = max(float(state["cash"]) / (1.0 + commission), 0.0)
            notional = min(notional, available_notional)
            shares = notional / trade_price if trade_price else 0.0
            fee = notional * commission
            cash_delta = -(notional + fee)
            old = state["positions"].get(code, {"shares": 0.0, "avg_price": trade_price})
            old_shares = float(old.get("shares", 0.0))
            new_shares = old_shares + shares
            avg_price = (
                (old_shares * float(old.get("avg_price", trade_price)) + shares * trade_price) / new_shares
                if new_shares
                else trade_price
            )
            state["positions"][code] = {
                "shares": new_shares,
                "avg_price": avg_price,
                "last_price": last_price,
                "market_value": new_shares * last_price,
            }
            state["cash"] += cash_delta
        else:
            old = state["positions"].get(code, {"shares": 0.0, "avg_price": trade_price})
            old_shares = float(old.get("shares", 0.0))
            shares = min(shares, old_shares)
            notional = shares * trade_price
            fee = notional * commission
            new_shares = old_shares - shares
            state["cash"] += notional - fee
            if new_shares <= 1e-8:
                state["positions"].pop(code, None)
            else:
                old["shares"] = new_shares
                old["last_price"] = last_price
                old["market_value"] = new_shares * last_price
                state["positions"][code] = old

        order = {
            "created_at": timestamp,
            "code": code,
            "side": side,
            "target_value": target_value,
            "current_value": current_value,
            "notional": notional,
            "status": "FILLED",
        }
        trade = {
            "trade_time": timestamp,
            "code": code,
            "side": side,
            "price": trade_price,
            "shares": shares,
            "notional": notional,
            "commission": fee,
            "slippage": slippage,
        }
        orders.append(order)
        trades.append(trade)

    state = mark_to_market(state, quotes)
    return state, orders, trades


def record_daily_pnl(state: dict[str, Any], path: str | Path = "data/paper_trading/daily_pnl.csv") -> Path:
    """Append one mark-to-market PnL row."""
    row = {
        "datetime": now_text(),
        "cash": state["cash"],
        "total_asset": state["total_asset"],
        "cumulative_return": state["cumulative_return"],
        "max_drawdown": state["max_drawdown"],
    }
    return append_csv_rows([row], path)
