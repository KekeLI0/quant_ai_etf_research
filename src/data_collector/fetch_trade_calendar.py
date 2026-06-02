"""Fetch A-share trade calendar from free data sources."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from src.data_collector.common import (
    CollectorError,
    ensure_non_empty_dataframe,
    load_dotenv_safely,
    retry_call,
    validate_required_fields,
    write_csv,
    write_parquet,
)
from src.utils.config import load_project_configs
from src.utils.date_utils import format_yyyymmdd, resolve_end_date
from src.utils.logger import get_logger
from src.utils.paths import PROJECT_ROOT


LOGGER = get_logger(__name__)


def _standardize_calendar(df: pd.DataFrame, source: str, exchange: str) -> pd.DataFrame:
    """Standardize trade calendar fields."""
    result = df.copy()
    if "trade_date" in result.columns and "cal_date" not in result.columns:
        result = result.rename(columns={"trade_date": "cal_date"})

    if "cal_date" not in result.columns:
        raise CollectorError(f"{source} calendar data does not contain cal_date/trade_date.")

    result["cal_date"] = pd.to_datetime(result["cal_date"]).dt.strftime("%Y%m%d")
    result["datetime"] = pd.to_datetime(result["cal_date"], format="%Y%m%d")
    result["exchange"] = result.get("exchange", exchange)
    if "is_open" not in result.columns:
        result["is_open"] = 1
    result["is_open"] = pd.to_numeric(result["is_open"], errors="coerce").fillna(0).astype(int)
    if "pretrade_date" not in result.columns:
        result["pretrade_date"] = result["cal_date"].where(result["is_open"].eq(1)).shift(1)
    result["source"] = source

    columns = ["datetime", "exchange", "cal_date", "is_open", "pretrade_date", "source"]
    return result[columns].sort_values("datetime").reset_index(drop=True)


def fetch_tushare_trade_calendar(start: str, end: str, exchange: str) -> pd.DataFrame:
    """Fetch trade calendar via Tushare free/basic API."""
    load_dotenv_safely()
    token = os.getenv("TUSHARE_TOKEN")
    if not token or token == "your_token_here":
        raise CollectorError(
            "TUSHARE_TOKEN is not set. Set it in your shell or .env, or use --source akshare."
        )

    def _fetch() -> pd.DataFrame:
        import tushare as ts

        pro = ts.pro_api(token)
        return pro.trade_cal(
            exchange=exchange,
            start_date=start,
            end_date=end,
            fields="exchange,cal_date,is_open,pretrade_date",
        )

    raw = retry_call(_fetch, operation_name="tushare trade_cal")
    ensure_non_empty_dataframe(raw, "tushare trade_cal")
    return _standardize_calendar(raw, source="tushare", exchange=exchange)


def fetch_akshare_trade_calendar(start: str, end: str, exchange: str) -> pd.DataFrame:
    """Fetch open trading dates via AkShare Sina calendar fallback."""

    def _fetch() -> pd.DataFrame:
        import akshare as ak

        return ak.tool_trade_date_hist_sina()

    raw = retry_call(_fetch, operation_name="akshare tool_trade_date_hist_sina")
    ensure_non_empty_dataframe(raw, "akshare trade calendar")
    calendar = _standardize_calendar(raw, source="akshare", exchange=exchange)
    start_ts = pd.to_datetime(start, format="%Y%m%d")
    end_ts = pd.to_datetime(end, format="%Y%m%d")
    return calendar.loc[calendar["datetime"].between(start_ts, end_ts)].reset_index(drop=True)


def fetch_trade_calendar(
    start: str,
    end: str,
    source: str,
    exchange: str,
    open_only: bool = False,
) -> pd.DataFrame:
    """Fetch trade calendar from source or auto fallback."""
    load_dotenv_safely()
    token = os.getenv("TUSHARE_TOKEN")
    tushare_ready = bool(token and token != "your_token_here")
    sources = ["tushare", "akshare"] if source == "auto" and tushare_ready else ["akshare"] if source == "auto" else [source]
    errors: list[str] = []

    for source_name in sources:
        try:
            if source_name == "tushare":
                calendar = fetch_tushare_trade_calendar(start=start, end=end, exchange=exchange)
            elif source_name == "akshare":
                calendar = fetch_akshare_trade_calendar(start=start, end=end, exchange=exchange)
            else:
                raise CollectorError(f"Unsupported trade calendar source: {source_name}")

            if open_only:
                calendar = calendar.loc[calendar["is_open"].eq(1)].reset_index(drop=True)
            validate_required_fields(
                calendar,
                required_fields=["datetime", "exchange", "cal_date", "is_open", "source"],
                context=f"{source_name} trade calendar",
            )
            return calendar
        except Exception as exc:  # noqa: BLE001 - fallback should continue across sources
            errors.append(f"{source_name}: {exc}")
            LOGGER.warning(f"Trade calendar source failed: {source_name}. Trying next source if available.")

    raise CollectorError("All trade calendar sources failed:\n" + "\n".join(errors))


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    calendar_config = configs["data_source"].get("trade_calendar", {})
    historical_config = configs["data_source"].get("historical_daily", {})

    parser = argparse.ArgumentParser(description="Fetch A-share trade calendar.")
    parser.add_argument("--start", default=historical_config.get("start_date", "2021-01-01"))
    parser.add_argument("--end", default=historical_config.get("end_date", "auto"))
    parser.add_argument("--source", choices=["auto", "tushare", "akshare"], default="auto")
    parser.add_argument("--exchange", default="SSE", help="Tushare exchange code, e.g. SSE.")
    parser.add_argument("--output", default=calendar_config.get("output_path", "data/raw/trade_calendar.parquet"))
    parser.add_argument("--open-only", action="store_true", help="Keep open trading days only.")
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args()

    start = format_yyyymmdd(args.start)
    end = format_yyyymmdd(resolve_end_date(args.end))
    output_path = PROJECT_ROOT / Path(args.output)

    calendar = fetch_trade_calendar(
        start=start,
        end=end,
        source=args.source,
        exchange=args.exchange,
        open_only=args.open_only,
    )
    parquet_path = write_parquet(calendar, output_path)
    csv_path = write_csv(calendar, output_path.with_suffix(".csv"))

    print(f"trade calendar saved: {parquet_path}")
    print(f"trade calendar csv saved: {csv_path}")
    print(f"rows: {len(calendar)}")
    print(f"source: {calendar['source'].iloc[0] if not calendar.empty else args.source}")


if __name__ == "__main__":
    main()
