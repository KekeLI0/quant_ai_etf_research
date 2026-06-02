"""Interactive Streamlit dashboard for ETF rotation research."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.backtest.run_backtest import read_clean_panel, read_predictions, run_rotation_backtest
from src.data_collector.code_mapper import load_universe
from src.paper_trading.portfolio_state import (
    DEFAULT_STATE_PATH,
    append_csv_rows,
    initial_state,
    load_state,
    mark_to_market,
    rebalance_portfolio,
    record_daily_pnl,
    save_state,
)
from src.paper_trading.run_paper_trading import build_paper_report
from src.paper_trading.signal_engine import generate_latest_signals, read_latest_quotes
from src.utils.paths import PROJECT_ROOT


MODEL_LABELS = {
    "Rule Baseline": "rule_baseline",
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "LightGBM": "lightgbm",
}


st.set_page_config(page_title="AI Quant ETF Research", layout="wide")


def path_exists(relative_path: str) -> bool:
    """Check project-relative path."""
    return (PROJECT_ROOT / relative_path).exists()


@st.cache_data(show_spinner=False)
def read_parquet(relative_path: str) -> pd.DataFrame:
    """Read a project-relative parquet file."""
    return pd.read_parquet(PROJECT_ROOT / relative_path)


@st.cache_data(show_spinner=False)
def read_csv(relative_path: str) -> pd.DataFrame:
    """Read a project-relative csv file."""
    return pd.read_csv(PROJECT_ROOT / relative_path)


def read_universe_frame() -> pd.DataFrame:
    """Load configured ETF universe."""
    rows = [item.__dict__ for item in load_universe(enabled_only=False)]
    return pd.DataFrame(rows)


def filter_trading_window(frame: pd.DataFrame, window: str, custom_dates: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """Filter a frame with datetime by dashboard time window."""
    if frame.empty or "datetime" not in frame.columns:
        return frame
    result = frame.copy()
    result["datetime"] = pd.to_datetime(result["datetime"]).dt.normalize()
    dates = pd.DatetimeIndex(sorted(result["datetime"].dropna().unique()))
    if len(dates) == 0:
        return result
    if window == "Today":
        keep = set(dates[-1:])
    elif window == "Last 5 Trading Days":
        keep = set(dates[-5:])
    elif window == "Last 20 Trading Days":
        keep = set(dates[-20:])
    elif window == "Last 60 Trading Days":
        keep = set(dates[-60:])
    else:
        start, end = custom_dates
        return result.loc[result["datetime"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    return result.loc[result["datetime"].isin(keep)].copy()


def select_codes(frame: pd.DataFrame, selected_codes: list[str]) -> pd.DataFrame:
    """Filter code frame when a code column exists."""
    if frame.empty or "code" not in frame.columns or not selected_codes:
        return frame
    return frame.loc[frame["code"].isin(selected_codes)].copy()


def render_market_overview(selected_codes: list[str], search_text: str) -> None:
    """Render realtime market overview."""
    st.subheader("Market Overview")
    if not path_exists("data/realtime/latest_quotes.csv"):
        st.info("No realtime quotes yet. Run the realtime snapshot collector once.")
        return
    quotes = read_csv("data/realtime/latest_quotes.csv")
    quotes = select_codes(quotes, selected_codes)
    if search_text:
        mask = quotes["code"].astype(str).str.contains(search_text, case=False) | quotes["name"].astype(str).str.contains(search_text, case=False)
        quotes = quotes.loc[mask]

    capture = quotes["capture_time"].dropna().iloc[0] if "capture_time" in quotes.columns and not quotes.empty else "n/a"
    source = ", ".join(sorted(quotes["source"].dropna().astype(str).unique())) if "source" in quotes.columns else "n/a"
    left, middle, right = st.columns(3)
    left.metric("Realtime ETFs", len(quotes))
    middle.metric("Last Snapshot", str(capture))
    right.metric("Source", source)

    st.dataframe(quotes.sort_values("pct_chg", ascending=False), use_container_width=True, hide_index=True)
    rank_left, rank_right = st.columns(2)
    with rank_left:
        st.caption("Pct Change Ranking")
        columns = [column for column in ["code", "name", "pct_chg", "last_price"] if column in quotes.columns]
        st.dataframe(quotes.sort_values("pct_chg", ascending=False)[columns].head(15), use_container_width=True, hide_index=True)
    with rank_right:
        st.caption("Amount Ranking")
        columns = [column for column in ["code", "name", "amount", "volume"] if column in quotes.columns]
        st.dataframe(quotes.sort_values("amount", ascending=False)[columns].head(15), use_container_width=True, hide_index=True)


def render_model_signals(model: str, top_k: int, selected_codes: list[str], window: str, custom_dates: tuple[pd.Timestamp, pd.Timestamp]) -> None:
    """Render latest model signals."""
    st.subheader("Model Signals")
    if not path_exists("data/predictions/prediction_panel.parquet"):
        st.info("No predictions yet. Train models and run the prediction command.")
        return
    predictions = read_parquet("data/predictions/prediction_panel.parquet")
    predictions["datetime"] = pd.to_datetime(predictions["datetime"]).dt.normalize()
    selected = predictions.loc[predictions["model"].eq(model)].copy()
    selected = select_codes(selected, selected_codes)
    selected = filter_trading_window(selected, window, custom_dates)
    if selected.empty:
        st.warning("No signal rows match the current filters.")
        return
    latest_date = selected["datetime"].max()
    latest = selected.loc[selected["datetime"].eq(latest_date)].sort_values("score", ascending=False)
    latest["rank"] = latest["score"].rank(method="first", ascending=False).astype(int)
    latest["signal"] = latest["rank"].le(top_k).astype(int)
    latest["reason"] = "模型分数排名第 " + latest["rank"].astype(str) + "；score=" + latest["score"].round(4).astype(str)

    st.caption(f"Signal date: {latest_date.date()} | execution target: next period")
    columns = [column for column in ["code", "name", "score", "rank", "signal", "reason", "split"] if column in latest.columns]
    st.dataframe(latest[columns].head(max(top_k, 15)), use_container_width=True, hide_index=True)

    if path_exists("reports/feature_importance.csv"):
        importance = read_csv("reports/feature_importance.csv")
        model_importance = importance.loc[importance["model"].eq(model)].sort_values("importance", ascending=False).head(15)
        if not model_importance.empty:
            fig = px.bar(model_importance, x="importance", y="feature", orientation="h", title="Feature Importance")
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
            st.plotly_chart(fig, use_container_width=True)


def render_backtest_lab(
    model: str,
    top_k: int,
    rebalance_freq: str,
    commission: float,
    slippage: float,
    initial_cash: float,
) -> None:
    """Render interactive backtest lab."""
    st.subheader("Backtest Lab")
    if not path_exists("data/clean/daily_clean_panel.parquet") or not path_exists("data/predictions/prediction_panel.parquet"):
        st.info("Clean prices and predictions are required before running backtests.")
        return

    run_clicked = st.button("Run Backtest", type="primary", use_container_width=False)
    if run_clicked or "dashboard_backtest" not in st.session_state:
        prices = read_clean_panel("data/clean/daily_clean_panel.parquet")
        predictions = read_predictions("data/predictions/prediction_panel.parquet", model=model, split="test")
        st.session_state["dashboard_backtest"] = run_rotation_backtest(
            clean_panel=prices,
            predictions=predictions,
            top_k=top_k,
            rebalance_freq=rebalance_freq,
            commission=commission,
            slippage=slippage,
            initial_cash=initial_cash,
        )

    equity, trades, metrics = st.session_state["dashboard_backtest"]
    if equity.empty:
        st.warning("Backtest returned no periods.")
        return
    metric_cols = st.columns(4)
    metric_cols[0].metric("Net Return", f"{metrics['net_cumulative_return']:.2%}")
    metric_cols[1].metric("Sharpe", f"{metrics['sharpe']:.2f}")
    metric_cols[2].metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
    metric_cols[3].metric("Average Turnover", f"{metrics['average_turnover']:.2f}")

    equity_frame = equity.copy()
    equity_frame["datetime"] = pd.to_datetime(equity_frame["datetime"])
    st.plotly_chart(px.line(equity_frame, x="datetime", y=["gross_equity", "equity"], title="Equity Curve"), use_container_width=True)
    st.plotly_chart(px.area(equity_frame, x="datetime", y="drawdown", title="Drawdown"), use_container_width=True)
    st.dataframe(pd.DataFrame([metrics]), use_container_width=True, hide_index=True)
    st.dataframe(trades.tail(200), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Backtest Result",
        data=equity.to_csv(index=False).encode("utf-8"),
        file_name="dashboard_backtest_equity_curve.csv",
        mime="text/csv",
    )


def read_table_if_exists(relative_path: str) -> pd.DataFrame:
    """Read csv table or return empty frame."""
    return read_csv(relative_path) if path_exists(relative_path) else pd.DataFrame()


def update_dashboard_paper_state(
    model: str,
    top_k: int,
    initial_cash: float,
    max_weight: float,
    commission: float,
    slippage: float,
    reset: bool = False,
    rebalance: bool = False,
) -> dict:
    """Update paper portfolio from dashboard actions."""
    if reset:
        state = initial_state(initial_cash=initial_cash)
        save_state(state)
    state = load_state(initial_cash=initial_cash)
    quotes = read_latest_quotes()
    state = mark_to_market(state, quotes)
    if rebalance:
        signals = generate_latest_signals(model=model, top_k=top_k)
        state, orders, trades = rebalance_portfolio(
            state=state,
            signals=signals,
            quotes=quotes,
            initial_cash=initial_cash,
            max_weight_per_asset=max_weight,
            commission=commission,
            slippage=slippage,
        )
        if orders:
            append_csv_rows(orders, "data/paper_trading/orders.csv")
        if trades:
            append_csv_rows(trades, "data/paper_trading/trades.csv")
    save_state(state)
    record_daily_pnl(state)
    build_paper_report(state)
    return state


def render_paper_trading(
    model: str,
    top_k: int,
    initial_cash: float,
    max_weight: float,
    commission: float,
    slippage: float,
) -> None:
    """Render paper trading controls and state."""
    st.subheader("Paper Trading")
    if not path_exists("data/realtime/latest_quotes.csv") or not path_exists("data/predictions/prediction_panel.parquet"):
        st.info("Realtime quotes and predictions are required before paper trading.")
        return

    controls = st.columns(4)
    if controls[0].button("Start Paper Trading", use_container_width=True):
        state = load_state(initial_cash=initial_cash)
        state["status"] = "active"
        save_state(state)
    if controls[1].button("Pause Paper Trading", use_container_width=True):
        state = load_state(initial_cash=initial_cash)
        state["status"] = "paused"
        save_state(state)
    if controls[2].button("Rebalance Now", type="primary", use_container_width=True):
        update_dashboard_paper_state(model, top_k, initial_cash, max_weight, commission, slippage, rebalance=True)
    if controls[3].button("Reset Portfolio", use_container_width=True):
        update_dashboard_paper_state(model, top_k, initial_cash, max_weight, commission, slippage, reset=True)

    state = load_state(initial_cash=initial_cash)
    quotes = read_latest_quotes()
    state = mark_to_market(state, quotes)
    save_state(state)
    metrics = st.columns(6)
    metrics[0].metric("Status", state.get("status", "active"))
    display_cash = 0.0 if abs(float(state["cash"])) < 1.0 else float(state["cash"])
    metrics[1].metric("Cash", f"{display_cash:,.0f}")
    metrics[2].metric("Total Asset", f"{state['total_asset']:,.0f}")
    metrics[3].metric("Return", f"{state['cumulative_return']:.2%}")
    metrics[4].metric("Max Drawdown", f"{state['max_drawdown']:.2%}")
    metrics[5].metric("Positions", len(state.get("positions", {})))

    positions = pd.DataFrame.from_dict(state.get("positions", {}), orient="index").reset_index().rename(columns={"index": "code"})
    st.caption("Current Holdings")
    st.dataframe(positions, use_container_width=True, hide_index=True)
    orders = read_table_if_exists("data/paper_trading/orders.csv")
    trades = read_table_if_exists("data/paper_trading/trades.csv")
    order_col, trade_col = st.columns(2)
    with order_col:
        st.caption("Orders")
        st.dataframe(orders.tail(100), use_container_width=True, hide_index=True)
    with trade_col:
        st.caption("Trades")
        st.dataframe(trades.tail(100), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Trades",
        data=trades.to_csv(index=False).encode("utf-8"),
        file_name="paper_trades.csv",
        mime="text/csv",
        disabled=trades.empty,
    )


def render_factor_analysis() -> None:
    """Render factor analysis outputs."""
    st.subheader("Factor Analysis")
    if not path_exists("reports/factor_ic_summary.csv"):
        st.info("No factor report yet. Run the factor analysis command.")
        return
    ic_summary = read_csv("reports/factor_ic_summary.csv")
    layered = read_table_if_exists("reports/factor_layered_returns.csv")
    coverage = read_table_if_exists("reports/factor_coverage.csv")
    st.dataframe(ic_summary, use_container_width=True, hide_index=True)
    factor = st.selectbox("Factor", ic_summary["factor"].tolist())
    cols = st.columns(2)
    with cols[0]:
        st.caption("Layered Returns")
        factor_layers = layered.loc[layered["factor"].eq(factor)] if not layered.empty else layered
        st.dataframe(factor_layers, use_container_width=True, hide_index=True)
        if not factor_layers.empty:
            st.plotly_chart(px.bar(factor_layers, x="layer", y="mean_forward_return", title=f"{factor} Layered Return"), use_container_width=True)
    with cols[1]:
        st.caption("Factor Coverage")
        st.dataframe(coverage, use_container_width=True, hide_index=True)


def render_data_quality() -> None:
    """Render data quality outputs."""
    st.subheader("Data Quality")
    missing = read_table_if_exists("reports/data_missing_summary.csv")
    realtime = read_table_if_exists("reports/realtime_snapshot_coverage.csv")
    anomalies = read_table_if_exists("reports/data_quality_anomalies.csv")
    if missing.empty and realtime.empty and anomalies.empty:
        st.info("No data quality outputs yet. Run the validation command.")
        return
    coverage_col, realtime_col = st.columns(2)
    with coverage_col:
        st.caption("Historical Coverage and Missing Data")
        st.dataframe(missing, use_container_width=True, hide_index=True)
    with realtime_col:
        st.caption("Realtime Snapshot Coverage")
        st.dataframe(realtime, use_container_width=True, hide_index=True)
    st.caption("Anomaly Records")
    st.dataframe(anomalies, use_container_width=True, hide_index=True)


def build_sidebar(universe: pd.DataFrame) -> dict:
    """Build sidebar controls."""
    st.sidebar.header("Research Controls")
    categories = sorted(universe["category"].dropna().astype(str).unique())
    default_categories = ["broad_index"] if "broad_index" in categories else categories[:1]
    selected_categories = st.sidebar.multiselect("ETF Categories", categories, default=default_categories)
    filtered_universe = universe.loc[universe["category"].isin(selected_categories)].copy()
    code_labels = {
        row.code: f"{row.code} {row.name}"
        for row in filtered_universe.itertuples()
    }
    selected_codes = st.sidebar.multiselect(
        "ETFs",
        list(code_labels),
        default=list(code_labels)[:5],
        format_func=lambda code: code_labels[code],
    )
    window = st.sidebar.selectbox(
        "Display Window",
        ["Today", "Last 5 Trading Days", "Last 20 Trading Days", "Last 60 Trading Days", "Custom Date Range"],
        index=3,
    )
    custom_start = st.sidebar.date_input("Custom Start", value=pd.Timestamp("2025-01-01").date())
    custom_end = st.sidebar.date_input("Custom End", value=pd.Timestamp.today().date())
    model_label = st.sidebar.selectbox("Model", list(MODEL_LABELS), index=3)
    top_k = st.sidebar.slider("Top K", min_value=1, max_value=10, value=5)
    rebalance_freq = st.sidebar.selectbox("Rebalance Freq", ["1d", "5d"], index=0)
    commission = st.sidebar.number_input("Commission", min_value=0.0, max_value=0.01, value=0.0003, step=0.0001, format="%.4f")
    slippage = st.sidebar.number_input("Slippage", min_value=0.0, max_value=0.01, value=0.0005, step=0.0001, format="%.4f")
    initial_cash = st.sidebar.number_input("Initial Cash", min_value=10_000.0, value=1_000_000.0, step=100_000.0)
    max_weight = st.sidebar.number_input("Max Weight Per Asset", min_value=0.01, max_value=1.0, value=0.25, step=0.05)
    search_text = st.sidebar.text_input("ETF Search", value="")
    return {
        "selected_codes": selected_codes,
        "window": window,
        "custom_dates": (pd.Timestamp(custom_start), pd.Timestamp(custom_end)),
        "model": MODEL_LABELS[model_label],
        "top_k": top_k,
        "rebalance_freq": rebalance_freq,
        "commission": commission,
        "slippage": slippage,
        "initial_cash": initial_cash,
        "max_weight": max_weight,
        "search_text": search_text,
    }


def main() -> None:
    """Render dashboard."""
    st.title("Interactive AI Quant Research System for ETF Rotation")

    universe = read_universe_frame()
    controls = build_sidebar(universe)
    tabs = st.tabs(
        [
            "Market Overview",
            "Model Signals",
            "Backtest Lab",
            "Paper Trading",
            "Factor Analysis",
            "Data Quality",
        ]
    )
    with tabs[0]:
        render_market_overview(controls["selected_codes"], controls["search_text"])
    with tabs[1]:
        render_model_signals(
            controls["model"],
            controls["top_k"],
            controls["selected_codes"],
            controls["window"],
            controls["custom_dates"],
        )
    with tabs[2]:
        render_backtest_lab(
            controls["model"],
            controls["top_k"],
            controls["rebalance_freq"],
            controls["commission"],
            controls["slippage"],
            controls["initial_cash"],
        )
    with tabs[3]:
        render_paper_trading(
            controls["model"],
            controls["top_k"],
            controls["initial_cash"],
            controls["max_weight"],
            controls["commission"],
            controls["slippage"],
        )
    with tabs[4]:
        render_factor_analysis()
    with tabs[5]:
        render_data_quality()


if __name__ == "__main__":
    main()
