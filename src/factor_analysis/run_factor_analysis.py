"""Run single-factor effectiveness analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collector.common import write_csv
from src.feature_engineering.build_factors import FACTOR_COLUMNS
from src.utils.paths import PROJECT_ROOT, ensure_directory


def read_panel(path: str | Path, name: str) -> pd.DataFrame:
    """Read parquet panel and normalize datetime."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(f"{name} not found: {panel_path}")
    frame = pd.read_parquet(panel_path)
    frame["datetime"] = pd.to_datetime(frame["datetime"]).dt.normalize()
    return frame


def calc_daily_corr(group: pd.DataFrame, factor: str, target: str, method: str) -> float:
    """Calculate one daily cross-sectional correlation."""
    valid = group[[factor, target]].dropna()
    if len(valid) < 3 or valid[factor].nunique() < 2 or valid[target].nunique() < 2:
        return np.nan
    return float(valid[factor].corr(valid[target], method=method))


def build_ic_summary(panel: pd.DataFrame, factors: list[str], target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build factor IC time series and summary."""
    ic_rows = []
    summary_rows = []
    for factor in factors:
        daily = panel.groupby("datetime").apply(
            lambda group: pd.Series(
                {
                    "ic": calc_daily_corr(group, factor, target, "pearson"),
                    "rank_ic": calc_daily_corr(group, factor, target, "spearman"),
                }
            ),
            include_groups=False,
        ).reset_index()
        daily["factor"] = factor
        ic_rows.append(daily)

        ic = daily["ic"].dropna()
        rank_ic = daily["rank_ic"].dropna()
        summary_rows.append(
            {
                "factor": factor,
                "ic_mean": ic.mean(),
                "ic_std": ic.std(),
                "icir": ic.mean() / ic.std() * np.sqrt(252) if ic.std() and not np.isnan(ic.std()) else np.nan,
                "rank_ic_mean": rank_ic.mean(),
                "rank_ic_std": rank_ic.std(),
                "rank_icir": rank_ic.mean() / rank_ic.std() * np.sqrt(252) if rank_ic.std() and not np.isnan(rank_ic.std()) else np.nan,
                "direction_stability": (np.sign(ic) == np.sign(ic.mean())).mean() if len(ic) else np.nan,
                "coverage": panel[factor].notna().mean(),
                "valid_days": len(ic),
            }
        )
    return pd.concat(ic_rows, ignore_index=True), pd.DataFrame(summary_rows).sort_values("rank_ic_mean", ascending=False)


def build_layered_returns(panel: pd.DataFrame, factors: list[str], target: str, layers: int = 5) -> pd.DataFrame:
    """Build quantile layered future return table."""
    rows = []
    for factor in factors:
        def _assign_layer(group: pd.DataFrame) -> pd.DataFrame:
            valid = group[[factor, target]].dropna().copy()
            if len(valid) < layers or valid[factor].nunique() < 2:
                valid["layer"] = pd.NA
                return valid
            valid["layer"] = pd.qcut(valid[factor].rank(method="first"), q=layers, labels=False, duplicates="drop") + 1
            return valid

        layered = panel.groupby("datetime", group_keys=False).apply(_assign_layer, include_groups=False)
        layered = layered.dropna(subset=["layer"])
        if layered.empty:
            continue
        summary = layered.groupby("layer")[target].agg(["mean", "count"]).reset_index()
        summary["factor"] = factor
        rows.append(summary.rename(columns={"mean": "mean_forward_return", "count": "sample_count"}))
    if not rows:
        return pd.DataFrame(columns=["factor", "layer", "mean_forward_return", "sample_count"])
    result = pd.concat(rows, ignore_index=True)
    return result[["factor", "layer", "mean_forward_return", "sample_count"]]


def write_factor_report(ic_summary: pd.DataFrame, layered_returns: pd.DataFrame, output_path: str | Path) -> Path:
    """Write markdown factor report."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    ensure_directory(path.parent)
    lines = [
        "# Factor Analysis Report",
        "",
        "## IC Summary",
        "",
        ic_summary.to_markdown(index=False),
        "",
        "## Layered Returns Preview",
        "",
        layered_returns.head(40).to_markdown(index=False) if not layered_returns.empty else "No layered returns available.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Run factor IC and layered return analysis.")
    parser.add_argument("--features", default="data/features/factor_panel.parquet")
    parser.add_argument("--labels", default="data/labels/label_panel.parquet")
    parser.add_argument("--target", default="future_excess_return_1d")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("reports")

    features = read_panel(args.features, "factor panel")
    labels = read_panel(args.labels, "label panel")
    label_cols = ["datetime", "code", args.target]
    panel = features.merge(labels[label_cols], on=["datetime", "code"], how="inner")
    factors = [factor for factor in FACTOR_COLUMNS if factor in panel.columns]

    ic_ts, ic_summary = build_ic_summary(panel, factors=factors, target=args.target)
    layered_returns = build_layered_returns(panel, factors=factors, target=args.target)

    ic_path = write_csv(ic_summary, PROJECT_ROOT / "reports" / "factor_ic_summary.csv")
    ic_ts_path = write_csv(ic_ts, PROJECT_ROOT / "reports" / "factor_ic_timeseries.csv")
    layered_path = write_csv(layered_returns, PROJECT_ROOT / "reports" / "factor_layered_returns.csv")
    report_path = write_factor_report(ic_summary, layered_returns, "reports/factor_report.md")

    print(f"factor report saved: {report_path}")
    print(f"factor IC summary saved: {ic_path}")
    print(f"factor IC timeseries saved: {ic_ts_path}")
    print(f"factor layered returns saved: {layered_path}")
    print(f"factors: {len(factors)}")


if __name__ == "__main__":
    main()
