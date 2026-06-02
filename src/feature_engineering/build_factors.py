"""Build ETF factor panel from clean daily data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collector.common import write_csv, write_parquet
from src.utils.paths import PROJECT_ROOT, ensure_directory


FACTOR_COLUMNS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_20d",
    "volatility_5d",
    "volatility_20d",
    "volume_ratio_5d",
    "amount_ratio_5d",
    "ma5_gap",
    "ma20_gap",
    "high_low_range",
    "ret_5d_rank",
    "amount_rank",
    "volatility_rank",
    "momentum_rank",
    "liquidity_rank",
    "reversal_rank",
    "momentum_score",
]


def read_clean_panel(path: str | Path) -> pd.DataFrame:
    """Read clean daily panel."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Clean panel not found: {panel_path}. Run `python -m src.data_cleaning.build_clean_panel` first."
        )
    panel = pd.read_parquet(panel_path)
    panel["datetime"] = pd.to_datetime(panel["datetime"]).dt.normalize()
    return panel.sort_values(["code", "datetime"]).reset_index(drop=True)


def add_time_series_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Add factors that use only current and historical daily observations."""
    result = panel.copy()
    grouped = result.groupby("code", group_keys=False)

    result["ret_1d"] = grouped["close"].pct_change(1)
    result["ret_3d"] = grouped["close"].pct_change(3)
    result["ret_5d"] = grouped["close"].pct_change(5)
    result["ret_20d"] = grouped["close"].pct_change(20)
    result["volatility_5d"] = grouped["ret_1d"].transform(lambda series: series.rolling(5, min_periods=3).std())
    result["volatility_20d"] = grouped["ret_1d"].transform(lambda series: series.rolling(20, min_periods=10).std())

    volume_ma5 = grouped["volume"].transform(lambda series: series.rolling(5, min_periods=3).mean())
    amount_ma5 = grouped["amount"].transform(lambda series: series.rolling(5, min_periods=3).mean())
    ma5 = grouped["close"].transform(lambda series: series.rolling(5, min_periods=3).mean())
    ma20 = grouped["close"].transform(lambda series: series.rolling(20, min_periods=10).mean())

    result["volume_ratio_5d"] = result["volume"] / volume_ma5.replace(0, np.nan)
    result["amount_ratio_5d"] = result["amount"] / amount_ma5.replace(0, np.nan)
    result["ma5_gap"] = result["close"] / ma5.replace(0, np.nan) - 1.0
    result["ma20_gap"] = result["close"] / ma20.replace(0, np.nan) - 1.0
    result["high_low_range"] = (result["high"] - result["low"]) / result["close"].replace(0, np.nan)
    return result


def add_cross_sectional_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Add per-date cross-sectional ranking factors."""
    result = panel.copy()
    rank_group = result.groupby("datetime")
    result["ret_5d_rank"] = rank_group["ret_5d"].rank(pct=True)
    result["amount_rank"] = rank_group["amount"].rank(pct=True)
    result["volatility_rank"] = rank_group["volatility_20d"].rank(pct=True, ascending=False)
    result["momentum_rank"] = rank_group["ret_20d"].rank(pct=True)
    result["liquidity_rank"] = rank_group["amount_ratio_5d"].rank(pct=True)
    result["reversal_rank"] = rank_group["ret_1d"].rank(pct=True, ascending=False)

    score_parts = [
        "ret_5d_rank",
        "momentum_rank",
        "amount_rank",
        "liquidity_rank",
        "volatility_rank",
    ]
    result["momentum_score"] = result[score_parts].mean(axis=1, skipna=True)
    return result


def build_factor_panel(clean_panel: pd.DataFrame) -> pd.DataFrame:
    """Build full factor panel."""
    panel = add_time_series_factors(clean_panel)
    panel = add_cross_sectional_factors(panel)
    columns = [
        "datetime",
        "code",
        "name",
        "category",
        "close",
        "volume",
        "amount",
    ] + FACTOR_COLUMNS
    available = [column for column in columns if column in panel.columns]
    return panel[available].sort_values(["datetime", "code"]).reset_index(drop=True)


def build_factor_coverage(factor_panel: pd.DataFrame) -> pd.DataFrame:
    """Build factor coverage statistics."""
    total_rows = len(factor_panel)
    rows = []
    for factor in FACTOR_COLUMNS:
        if factor not in factor_panel.columns:
            continue
        non_null = int(factor_panel[factor].notna().sum())
        rows.append(
            {
                "factor": factor,
                "non_null_rows": non_null,
                "total_rows": total_rows,
                "coverage": non_null / total_rows if total_rows else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("factor").reset_index(drop=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Build ETF factor panel.")
    parser.add_argument("--input", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--output", default="data/features/factor_panel.parquet")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/features")
    ensure_directory("reports")

    clean_panel = read_clean_panel(args.input)
    factor_panel = build_factor_panel(clean_panel)
    factor_coverage = build_factor_coverage(factor_panel)

    output_path = write_parquet(factor_panel, PROJECT_ROOT / args.output)
    coverage_path = write_csv(factor_coverage, PROJECT_ROOT / "reports" / "factor_coverage.csv")
    print(f"factor panel saved: {output_path}")
    print(f"factor coverage saved: {coverage_path}")
    print(f"rows: {len(factor_panel)}")
    print(f"factors: {len(factor_coverage)}")


if __name__ == "__main__":
    main()
