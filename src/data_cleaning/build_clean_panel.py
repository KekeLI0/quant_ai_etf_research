"""Build a standardized clean daily ETF panel from raw collector outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_collector.code_mapper import normalize_code
from src.data_collector.common import CollectorError, coerce_numeric_columns, validate_required_fields, write_csv, write_parquet
from src.utils.config import load_project_configs
from src.utils.logger import get_logger
from src.utils.paths import PROJECT_ROOT, ensure_directory


LOGGER = get_logger(__name__)

RAW_DAILY_NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "change",
    "pct_chg",
    "volume",
    "amount",
    "turnover",
    "amplitude",
]

CLEAN_DAILY_COLUMNS = [
    "datetime",
    "code",
    "name",
    "category",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "change",
    "pct_chg",
    "volume",
    "amount",
    "turnover",
    "amplitude",
    "source",
]


def read_raw_daily(input_dir: str | Path) -> pd.DataFrame:
    """Read raw daily data from a panel parquet or per-code parquet files."""
    directory = Path(input_dir)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory

    panel_path = directory / "daily_panel.parquet"
    if panel_path.exists():
        return pd.read_parquet(panel_path)

    by_code_dir = directory / "by_code"
    files = sorted(by_code_dir.glob("*.parquet")) if by_code_dir.exists() else []
    if files:
        return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)

    raise FileNotFoundError(
        f"No raw daily data found under {directory}. Run "
        "`python -m src.data_collector.fetch_daily_data --start 20210101 --end auto` first."
    )


def standardize_clean_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize fields, date type, code format, numerics, and duplicates."""
    required_raw = ["datetime", "code", "open", "high", "low", "close", "volume", "amount", "source"]
    validate_required_fields(raw, required_raw, "raw daily panel")

    panel = raw.copy()
    panel["datetime"] = pd.to_datetime(panel["datetime"], errors="coerce").dt.normalize()
    panel["code"] = panel["code"].map(normalize_code)

    for column in ["name", "category", "source"]:
        if column not in panel.columns:
            panel[column] = ""

    panel = coerce_numeric_columns(panel, RAW_DAILY_NUMERIC_COLUMNS)
    panel = panel.dropna(subset=["datetime", "code", "open", "high", "low", "close"])
    panel = panel.sort_values(["code", "datetime"]).drop_duplicates(["code", "datetime"], keep="last")

    if "pre_close" not in panel.columns:
        panel["pre_close"] = pd.NA
    panel["pre_close"] = pd.to_numeric(panel["pre_close"], errors="coerce")
    panel["pre_close"] = panel.groupby("code")["pre_close"].transform(lambda series: series.ffill())
    shifted_close = panel.groupby("code")["close"].shift(1)
    panel["pre_close"] = panel["pre_close"].fillna(shifted_close).infer_objects(copy=False)

    if "change" not in panel.columns:
        panel["change"] = panel["close"] - panel["pre_close"]
    panel["change"] = panel["change"].fillna(panel["close"] - panel["pre_close"])

    if "pct_chg" not in panel.columns:
        panel["pct_chg"] = (panel["close"] / panel["pre_close"] - 1.0) * 100
    panel["pct_chg"] = panel["pct_chg"].fillna((panel["close"] / panel["pre_close"] - 1.0) * 100)

    for column in ["turnover", "amplitude"]:
        if column not in panel.columns:
            panel[column] = pd.NA

    panel["return_1d"] = panel.groupby("code")["close"].pct_change()
    panel["dollar_volume"] = panel["amount"]
    panel["is_ohlc_valid"] = (
        panel["high"].ge(panel[["open", "close", "low"]].max(axis=1))
        & panel["low"].le(panel[["open", "close", "high"]].min(axis=1))
        & panel["open"].gt(0)
        & panel["high"].gt(0)
        & panel["low"].gt(0)
        & panel["close"].gt(0)
    )

    ordered_columns = CLEAN_DAILY_COLUMNS + ["return_1d", "dollar_volume", "is_ohlc_valid"]
    available = [column for column in ordered_columns if column in panel.columns]
    extras = [column for column in panel.columns if column not in available]
    return panel[available + extras].reset_index(drop=True)


def write_clean_outputs(panel: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist clean panel parquet and a compact metadata csv."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    parquet_path = write_parquet(panel, path)

    summary = (
        panel.groupby("code")
        .agg(
            name=("name", "first"),
            category=("category", "first"),
            start_date=("datetime", "min"),
            end_date=("datetime", "max"),
            rows=("datetime", "size"),
            source=("source", lambda values: ",".join(sorted(set(map(str, values))))),
        )
        .reset_index()
    )
    summary["start_date"] = pd.to_datetime(summary["start_date"]).dt.strftime("%Y-%m-%d")
    summary["end_date"] = pd.to_datetime(summary["end_date"]).dt.strftime("%Y-%m-%d")
    write_csv(summary, path.with_name("daily_clean_summary.csv"))
    return parquet_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    raw_dir = configs["data_source"]["historical_daily"].get("output_dir", "data/raw/daily")
    parser = argparse.ArgumentParser(description="Build clean ETF daily panel.")
    parser.add_argument("--input-dir", default=raw_dir)
    parser.add_argument("--output", default="data/clean/daily_clean_panel.parquet")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("data/clean")

    raw = read_raw_daily(args.input_dir)
    clean = standardize_clean_panel(raw)
    if clean.empty:
        raise CollectorError("Clean daily panel is empty after standardization.")

    output_path = write_clean_outputs(clean, args.output)
    print(f"clean daily panel saved: {output_path}")
    print(f"rows: {len(clean)}")
    print(f"codes: {clean['code'].nunique()}")


if __name__ == "__main__":
    main()
