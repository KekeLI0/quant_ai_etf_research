"""Fetch free real-time ETF market snapshots from AkShare."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data_collector.code_mapper import load_universe, normalize_code
from src.data_collector.common import (
    coerce_numeric_columns,
    ensure_non_empty_dataframe,
    retry_call,
    validate_required_fields,
    write_csv,
    write_parquet,
)
from src.utils.config import load_project_configs
from src.utils.date_utils import CN_TZ, is_a_share_trading_time
from src.utils.logger import get_logger
from src.utils.paths import PROJECT_ROOT, ensure_directory


LOGGER = get_logger(__name__)

REALTIME_NUMERIC_COLUMNS = [
    "last_price",
    "pct_chg",
    "volume",
    "amount",
    "turnover",
    "high",
    "low",
    "open",
    "pre_close",
]


def _parse_codes(codes: str | None) -> list[str]:
    """Parse comma-separated codes or load the enabled universe."""
    if not codes:
        return [item.code for item in load_universe(enabled_only=True)]
    return [normalize_code(code.strip()) for code in codes.split(",") if code.strip()]


def fetch_akshare_realtime_snapshot(codes: list[str]) -> pd.DataFrame:
    """Fetch and standardize AkShare ETF spot snapshot."""

    def _fetch() -> pd.DataFrame:
        import akshare as ak

        return ak.fund_etf_spot_em()

    raw = retry_call(_fetch, operation_name="akshare fund_etf_spot_em")
    ensure_non_empty_dataframe(raw, "akshare realtime ETF snapshot")

    rename_map = {
        "代码": "code",
        "名称": "name",
        "最新价": "last_price",
        "涨跌幅": "pct_chg",
        "成交量": "volume",
        "成交额": "amount",
        "换手率": "turnover",
        "最高价": "high",
        "最低价": "low",
        "开盘价": "open",
        "昨收": "pre_close",
        "更新时间": "quote_time",
    }
    result = raw.rename(columns=rename_map).copy()
    if "code" not in result.columns:
        raise ValueError("AkShare realtime snapshot does not contain code column.")

    result["code"] = result["code"].map(normalize_code)
    universe_codes = set(codes)
    result = result.loc[result["code"].isin(universe_codes)].copy()
    ensure_non_empty_dataframe(result, "filtered realtime ETF snapshot")

    capture_time = pd.Timestamp.now(tz=CN_TZ).isoformat(timespec="seconds")
    result["capture_time"] = capture_time
    result["source"] = "akshare"
    result = coerce_numeric_columns(result, REALTIME_NUMERIC_COLUMNS)

    preferred_columns = [
        "capture_time",
        "code",
        "name",
        "last_price",
        "pct_chg",
        "volume",
        "amount",
        "turnover",
        "high",
        "low",
        "open",
        "pre_close",
        "quote_time",
        "source",
    ]
    columns = [column for column in preferred_columns if column in result.columns]
    extras = [column for column in result.columns if column not in columns]
    return result[columns + extras].sort_values("code").reset_index(drop=True)


def save_snapshot(snapshot: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Save a timestamped parquet snapshot and latest csv mirror."""
    capture_ts = pd.to_datetime(snapshot["capture_time"].iloc[0])
    day_dir = ensure_directory(output_dir / "snapshots" / capture_ts.strftime("%Y%m%d"))
    parquet_path = write_parquet(snapshot, day_dir / f"snapshot_{capture_ts.strftime('%H%M%S')}.parquet")
    csv_path = write_csv(snapshot, output_dir / "latest_quotes.csv")
    return parquet_path, csv_path


def collect_once(codes: list[str], output_dir: Path) -> pd.DataFrame:
    """Fetch one realtime snapshot and persist it."""
    required_fields = load_project_configs()["data_source"]["realtime_snapshot"]["required_fields"]
    snapshot = fetch_akshare_realtime_snapshot(codes)
    validate_required_fields(snapshot, required_fields=required_fields, context="realtime snapshot")
    parquet_path, csv_path = save_snapshot(snapshot, output_dir)
    print(f"realtime snapshot saved: {parquet_path}")
    print(f"latest quotes csv saved: {csv_path}")
    print(f"rows: {len(snapshot)}")
    return snapshot


def run_loop(codes: list[str], output_dir: Path, interval_minutes: int, allow_outside_hours: bool) -> None:
    """Run the snapshot collector loop."""
    print(f"starting realtime collector loop; interval_minutes={interval_minutes}")
    while True:
        if allow_outside_hours or is_a_share_trading_time():
            try:
                collect_once(codes, output_dir)
            except Exception as exc:  # noqa: BLE001 - long-running collector should continue
                LOGGER.warning(f"Realtime snapshot failed: {exc}")
        else:
            LOGGER.info("Outside A-share trading hours. Waiting for next interval.")
        time.sleep(interval_minutes * 60)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    realtime_config = configs["data_source"].get("realtime_snapshot", {})

    parser = argparse.ArgumentParser(description="Fetch AkShare realtime ETF snapshot.")
    parser.add_argument("--once", action="store_true", help="Fetch one snapshot and exit.")
    parser.add_argument("--codes", default=None, help="Comma-separated ETF codes. Defaults to enabled universe.")
    parser.add_argument("--output-dir", default=realtime_config.get("output_dir", "data/realtime"))
    parser.add_argument("--interval-minutes", type=int, default=int(realtime_config.get("interval_minutes", 5)))
    parser.add_argument(
        "--allow-outside-hours",
        action="store_true",
        help="Collect even outside regular A-share trading sessions.",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args()

    codes = _parse_codes(args.codes)
    output_dir = ensure_directory(PROJECT_ROOT / Path(args.output_dir))

    if args.once:
        collect_once(codes, output_dir)
    else:
        run_loop(
            codes=codes,
            output_dir=output_dir,
            interval_minutes=args.interval_minutes,
            allow_outside_hours=args.allow_outside_hours,
        )


if __name__ == "__main__":
    main()
