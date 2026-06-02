"""Build future-return labels for ETF rotation modeling."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_parquet
from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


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


def build_label_panel(clean_panel: pd.DataFrame, benchmark_code: str, include_5d: bool = True) -> pd.DataFrame:
    """Build labels using future returns, with benchmark mapped by date."""
    panel = clean_panel.copy().sort_values(["code", "datetime"]).reset_index(drop=True)
    grouped = panel.groupby("code", group_keys=False)
    panel["future_return_1d"] = grouped["close"].shift(-1) / panel["close"] - 1.0

    if include_5d:
        panel["future_return_5d"] = grouped["close"].shift(-5) / panel["close"] - 1.0

    benchmark = panel.loc[panel["code"].eq(benchmark_code), ["datetime", "future_return_1d"]].rename(
        columns={"future_return_1d": "benchmark_future_return_1d"}
    )
    if benchmark.empty:
        benchmark = (
            panel.groupby("datetime")["future_return_1d"]
            .mean()
            .reset_index()
            .rename(columns={"future_return_1d": "benchmark_future_return_1d"})
        )
        benchmark_source = "cross_section_mean"
    else:
        benchmark_source = benchmark_code

    labels = panel.merge(benchmark, on="datetime", how="left")
    labels["future_excess_return_1d"] = labels["future_return_1d"] - labels["benchmark_future_return_1d"]
    labels["label_outperform"] = (labels["future_excess_return_1d"] > 0).astype("Int64")
    labels.loc[labels["future_excess_return_1d"].isna(), "label_outperform"] = pd.NA

    if include_5d:
        benchmark_5d = panel.loc[panel["code"].eq(benchmark_code), ["datetime", "future_return_5d"]].rename(
            columns={"future_return_5d": "benchmark_future_return_5d"}
        )
        if benchmark_5d.empty:
            benchmark_5d = (
                panel.groupby("datetime")["future_return_5d"]
                .mean()
                .reset_index()
                .rename(columns={"future_return_5d": "benchmark_future_return_5d"})
            )
        labels = labels.merge(benchmark_5d, on="datetime", how="left")
        labels["future_excess_return_5d"] = labels["future_return_5d"] - labels["benchmark_future_return_5d"]
        labels["label_outperform_5d"] = (labels["future_excess_return_5d"] > 0).astype("Int64")
        labels.loc[labels["future_excess_return_5d"].isna(), "label_outperform_5d"] = pd.NA

    labels["benchmark_source"] = benchmark_source
    columns = [
        "datetime",
        "code",
        "name",
        "category",
        "close",
        "future_return_1d",
        "benchmark_future_return_1d",
        "future_excess_return_1d",
        "label_outperform",
        "future_return_5d",
        "benchmark_future_return_5d",
        "future_excess_return_5d",
        "label_outperform_5d",
        "benchmark_source",
    ]
    available = [column for column in columns if column in labels.columns]
    return labels[available].sort_values(["datetime", "code"]).reset_index(drop=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    benchmark_code = configs["strategy"]["benchmark"]["code"]
    parser = argparse.ArgumentParser(description="Build future-return ETF labels.")
    parser.add_argument("--input", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--output", default="data/labels/label_panel.parquet")
    parser.add_argument("--benchmark-code", default=benchmark_code)
    parser.add_argument("--no-5d", action="store_true")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/labels")

    clean_panel = read_clean_panel(args.input)
    labels = build_label_panel(clean_panel, benchmark_code=args.benchmark_code, include_5d=not args.no_5d)
    output_path = write_parquet(labels, PROJECT_ROOT / args.output)
    print(f"label panel saved: {output_path}")
    print(f"rows: {len(labels)}")
    print(f"labeled rows: {labels['label_outperform'].notna().sum()}")
    print(f"benchmark source: {labels['benchmark_source'].iloc[0] if not labels.empty else args.benchmark_code}")


if __name__ == "__main__":
    main()
