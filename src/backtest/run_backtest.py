"""Run Top-K ETF rotation backtest with transaction costs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collector.common import write_csv
from src.utils.paths import PROJECT_ROOT, ensure_directory


def read_clean_panel(path: str | Path) -> pd.DataFrame:
    """Read clean price panel and add forward returns."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(f"Clean panel not found: {panel_path}")
    panel = pd.read_parquet(panel_path)
    panel["datetime"] = pd.to_datetime(panel["datetime"]).dt.normalize()
    panel = panel.sort_values(["code", "datetime"]).reset_index(drop=True)
    panel["next_datetime"] = panel.groupby("code")["datetime"].shift(-1)
    panel["future_return_1d"] = panel.groupby("code")["close"].shift(-1) / panel["close"] - 1.0
    return panel


def read_predictions(path: str | Path, model: str, split: str = "test") -> pd.DataFrame:
    """Read prediction panel for one model."""
    pred_path = Path(path)
    if not pred_path.is_absolute():
        pred_path = PROJECT_ROOT / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction panel not found: {pred_path}")
    predictions = pd.read_parquet(pred_path)
    predictions["datetime"] = pd.to_datetime(predictions["datetime"]).dt.normalize()
    selected = predictions.loc[predictions["model"].eq(model)].copy()
    if split != "all" and "split" in selected.columns:
        selected = selected.loc[selected["split"].eq(split)].copy()
    if selected.empty:
        raise ValueError(f"No predictions found for model={model}, split={split}.")
    return selected


def parse_rebalance_days(value: str) -> int:
    """Parse rebalance frequency string."""
    value = value.lower().strip()
    if value.endswith("d"):
        return max(1, int(value[:-1]))
    return max(1, int(value))


def build_weight_panel(predictions: pd.DataFrame, top_k: int, rebalance_freq: str) -> pd.DataFrame:
    """Build daily target weights from prediction ranks."""
    rebalance_days = parse_rebalance_days(rebalance_freq)
    dates = sorted(predictions["datetime"].dropna().unique())
    current_weights: dict[str, float] = {}
    rows = []

    for idx, date in enumerate(dates):
        day = predictions.loc[predictions["datetime"].eq(date)].sort_values("score", ascending=False)
        is_rebalance = idx % rebalance_days == 0
        if is_rebalance:
            selected = day.head(top_k)
            if selected.empty:
                current_weights = {}
            else:
                weight = 1.0 / len(selected)
                current_weights = {code: weight for code in selected["code"]}
        for code, weight in current_weights.items():
            rows.append({"datetime": date, "code": code, "target_weight": weight, "is_rebalance": is_rebalance})

    return pd.DataFrame(rows)


def run_rotation_backtest(
    clean_panel: pd.DataFrame,
    predictions: pd.DataFrame,
    top_k: int,
    rebalance_freq: str,
    commission: float,
    slippage: float,
    initial_cash: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run Top-K equal-weight ETF rotation backtest."""
    weights = build_weight_panel(predictions, top_k=top_k, rebalance_freq=rebalance_freq)
    returns = clean_panel[["datetime", "next_datetime", "code", "future_return_1d"]].dropna()
    panel = weights.merge(returns, on=["datetime", "code"], how="left").dropna(subset=["future_return_1d"])

    dates = sorted(panel["datetime"].unique())
    equity = initial_cash
    gross_equity = initial_cash
    previous_weights: dict[str, float] = {}
    equity_rows = []
    trade_rows = []

    for date in dates:
        day = panel.loc[panel["datetime"].eq(date)].copy()
        current_weights = dict(zip(day["code"], day["target_weight"]))
        is_rebalance = bool(day["is_rebalance"].iloc[0])

        if is_rebalance:
            all_codes = sorted(set(previous_weights) | set(current_weights))
            turnover = sum(abs(current_weights.get(code, 0.0) - previous_weights.get(code, 0.0)) for code in all_codes)
            for code in all_codes:
                old_weight = previous_weights.get(code, 0.0)
                new_weight = current_weights.get(code, 0.0)
                if abs(new_weight - old_weight) > 1e-12:
                    trade_rows.append(
                        {
                            "datetime": pd.Timestamp(date).strftime("%Y-%m-%d"),
                            "code": code,
                            "old_weight": old_weight,
                            "new_weight": new_weight,
                            "weight_change": new_weight - old_weight,
                            "turnover": abs(new_weight - old_weight),
                            "commission": commission,
                            "slippage": slippage,
                        }
                    )
            previous_weights = current_weights
        else:
            turnover = 0.0

        gross_return = float((day["target_weight"] * day["future_return_1d"]).sum())
        cost = turnover * (commission + slippage)
        net_return = gross_return - cost
        gross_equity *= 1.0 + gross_return
        equity *= 1.0 + net_return
        next_datetime = day["next_datetime"].dropna().iloc[0]
        equity_rows.append(
            {
                "signal_date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "datetime": pd.Timestamp(next_datetime).strftime("%Y-%m-%d"),
                "gross_return": gross_return,
                "cost": cost,
                "net_return": net_return,
                "gross_equity": gross_equity,
                "equity": equity,
                "turnover": turnover,
                "holding_count": len(current_weights),
            }
        )

    equity_curve = pd.DataFrame(equity_rows)
    equity_curve["cummax"] = equity_curve["equity"].cummax()
    equity_curve["drawdown"] = equity_curve["equity"] / equity_curve["cummax"] - 1.0
    trade_records = pd.DataFrame(trade_rows)
    metrics = calculate_metrics(equity_curve, initial_cash=initial_cash)
    return equity_curve, trade_records, metrics


def calculate_metrics(equity_curve: pd.DataFrame, initial_cash: float) -> dict[str, float]:
    """Calculate backtest metrics."""
    if equity_curve.empty:
        return {}
    net_returns = equity_curve["net_return"]
    gross_returns = equity_curve["gross_return"]
    cumulative_return = equity_curve["equity"].iloc[-1] / initial_cash - 1.0
    gross_cumulative_return = equity_curve["gross_equity"].iloc[-1] / initial_cash - 1.0
    annualized_return = (1.0 + cumulative_return) ** (252 / max(len(equity_curve), 1)) - 1.0
    annualized_vol = net_returns.std() * np.sqrt(252)
    sharpe = annualized_return / annualized_vol if annualized_vol and not np.isnan(annualized_vol) else np.nan
    return {
        "gross_cumulative_return": float(gross_cumulative_return),
        "net_cumulative_return": float(cumulative_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(equity_curve["drawdown"].min()),
        "total_cost": float(equity_curve["cost"].sum()),
        "average_turnover": float(equity_curve["turnover"].mean()),
        "days": float(len(equity_curve)),
        "gross_mean_daily_return": float(gross_returns.mean()),
        "net_mean_daily_return": float(net_returns.mean()),
    }


def write_backtest_report(metrics: dict[str, float], output_path: str | Path) -> Path:
    """Write markdown backtest report."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    ensure_directory(path.parent)
    metrics_df = pd.DataFrame([{"metric": key, "value": value} for key, value in metrics.items()])
    path.write_text("# Baseline Strategy Report\n\n" + metrics_df.to_markdown(index=False) + "\n", encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Run Top-K ETF rotation backtest.")
    parser.add_argument("--prices", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--predictions", default="data/predictions/prediction_panel.parquet")
    parser.add_argument("--model", default="lightgbm")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rebalance-freq", default="1d")
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--slippage", type=float, default=0.0005)
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/backtest")
    ensure_directory("reports")

    clean_panel = read_clean_panel(args.prices)
    predictions = read_predictions(args.predictions, model=args.model, split=args.split)
    equity_curve, trade_records, metrics = run_rotation_backtest(
        clean_panel=clean_panel,
        predictions=predictions,
        top_k=args.top_k,
        rebalance_freq=args.rebalance_freq,
        commission=args.commission,
        slippage=args.slippage,
        initial_cash=args.initial_cash,
    )

    equity_path = write_csv(equity_curve, PROJECT_ROOT / "data/backtest/baseline_equity_curve.csv")
    trades_path = write_csv(trade_records, PROJECT_ROOT / "data/backtest/baseline_trade_records.csv")
    metrics_path = write_csv(pd.DataFrame([metrics]), PROJECT_ROOT / "data/backtest/baseline_metrics.csv")
    report_path = write_backtest_report(metrics, "reports/baseline_strategy_report.md")
    print(f"equity curve saved: {equity_path}")
    print(f"trade records saved: {trades_path}")
    print(f"metrics saved: {metrics_path}")
    print(f"backtest report saved: {report_path}")
    print(f"net cumulative return: {metrics.get('net_cumulative_return', float('nan')):.4f}")
    print(f"max drawdown: {metrics.get('max_drawdown', float('nan')):.4f}")


if __name__ == "__main__":
    main()
