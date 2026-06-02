"""Fetch historical daily ETF data from free data sources."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from src.data_collector.code_mapper import (
    EtfInfo,
    load_universe,
    normalize_code,
    to_akshare_symbol,
    to_baostock_code,
    to_tushare_code,
    universe_lookup,
)
from src.data_collector.common import (
    CollectorError,
    coerce_numeric_columns,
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
from src.utils.paths import PROJECT_ROOT, ensure_directory


LOGGER = get_logger(__name__)

DAILY_NUMERIC_COLUMNS = [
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


def _metadata_for_code(code: str, lookup: dict[str, EtfInfo]) -> tuple[str, str]:
    info = lookup.get(normalize_code(code))
    if info is None:
        return "", ""
    return info.name, info.category


def _finalize_daily_frame(
    df: pd.DataFrame,
    code: str,
    source: str,
    name: str = "",
    category: str = "",
) -> pd.DataFrame:
    """Finalize common daily data schema."""
    result = df.copy()
    result["datetime"] = pd.to_datetime(result["datetime"])
    result["code"] = normalize_code(code)
    result["name"] = name
    result["category"] = category
    result["source"] = source
    result = coerce_numeric_columns(result, DAILY_NUMERIC_COLUMNS)

    preferred_columns = [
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
    columns = [column for column in preferred_columns if column in result.columns]
    extras = [column for column in result.columns if column not in columns]
    result = result[columns + extras]
    result = result.sort_values(["code", "datetime"]).drop_duplicates(["code", "datetime"])
    return result.reset_index(drop=True)


def fetch_akshare_daily(code: str, start: str, end: str, adjust: str, name: str, category: str) -> pd.DataFrame:
    """Fetch one ETF daily panel from AkShare Eastmoney fund API."""
    symbol = to_akshare_symbol(code)

    def _fetch() -> pd.DataFrame:
        import akshare as ak

        return ak.fund_etf_hist_em(
            symbol=symbol,
            period="daily",
            start_date=start,
            end_date=end,
            adjust=adjust,
        )

    raw = retry_call(_fetch, operation_name=f"akshare daily {code}")
    ensure_non_empty_dataframe(raw, f"akshare daily {code}")

    rename_map = {
        "日期": "datetime",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_chg",
        "涨跌额": "change",
        "换手率": "turnover",
    }
    standardized = raw.rename(columns=rename_map)
    return _finalize_daily_frame(standardized, code=code, source="akshare", name=name, category=category)


def fetch_baostock_daily(code: str, start: str, end: str, adjust: str, name: str, category: str) -> pd.DataFrame:
    """Fetch one ETF daily panel from BaoStock as historical fallback."""
    bs_code = to_baostock_code(code)
    start_date = pd.to_datetime(start, format="%Y%m%d").strftime("%Y-%m-%d")
    end_date = pd.to_datetime(end, format="%Y%m%d").strftime("%Y-%m-%d")
    adjustflag = {"": "3", "qfq": "2", "hfq": "1"}.get(adjust, "3")

    def _fetch() -> pd.DataFrame:
        import baostock as bs

        login_result = bs.login()
        if login_result.error_code != "0":
            raise CollectorError(f"BaoStock login failed: {login_result.error_msg}")
        try:
            query = bs.query_history_k_data_plus(
                bs_code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adjustflag,
            )
            rows = []
            while query.error_code == "0" and query.next():
                rows.append(query.get_row_data())
            if query.error_code != "0":
                raise CollectorError(f"BaoStock query failed: {query.error_msg}")
            return pd.DataFrame(rows, columns=query.fields)
        finally:
            bs.logout()

    raw = retry_call(_fetch, operation_name=f"baostock daily {code}")
    ensure_non_empty_dataframe(raw, f"baostock daily {code}")
    standardized = raw.rename(
        columns={
            "date": "datetime",
            "preclose": "pre_close",
            "turn": "turnover",
            "pctChg": "pct_chg",
        }
    )
    return _finalize_daily_frame(standardized, code=code, source="baostock", name=name, category=category)


def fetch_tushare_daily(code: str, start: str, end: str, name: str, category: str) -> pd.DataFrame:
    """Fetch one ETF daily panel from Tushare fund_daily if available."""
    load_dotenv_safely()
    token = os.getenv("TUSHARE_TOKEN")
    if not token or token == "your_token_here":
        raise CollectorError("TUSHARE_TOKEN is not set. Tushare daily fallback skipped.")

    ts_code = to_tushare_code(code)

    def _fetch() -> pd.DataFrame:
        import tushare as ts

        pro = ts.pro_api(token)
        return pro.fund_daily(ts_code=ts_code, start_date=start, end_date=end)

    raw = retry_call(_fetch, operation_name=f"tushare fund_daily {code}")
    ensure_non_empty_dataframe(raw, f"tushare fund_daily {code}")
    standardized = raw.rename(
        columns={
            "trade_date": "datetime",
            "ts_code": "code",
            "vol": "volume",
        }
    )
    return _finalize_daily_frame(standardized, code=code, source="tushare", name=name, category=category)


def fetch_one_daily(
    code: str,
    start: str,
    end: str,
    adjust: str,
    source: str,
    lookup: dict[str, EtfInfo],
    min_rows: int = 200,
) -> pd.DataFrame:
    """Fetch one ETF daily panel with source fallback."""
    normalized = normalize_code(code)
    name, category = _metadata_for_code(normalized, lookup)
    sources = ["akshare", "baostock", "tushare"] if source == "auto" else [source]
    errors: list[str] = []

    for source_name in sources:
        try:
            if source_name == "akshare":
                frame = fetch_akshare_daily(normalized, start, end, adjust, name, category)
            if source_name == "baostock":
                frame = fetch_baostock_daily(normalized, start, end, adjust, name, category)
            if source_name == "tushare":
                frame = fetch_tushare_daily(normalized, start, end, name, category)
            if source_name not in {"akshare", "baostock", "tushare"}:
                raise CollectorError(f"Unsupported daily source: {source_name}")
            if len(frame) < min_rows:
                raise CollectorError(f"{source_name} returned too few rows for {normalized}: {len(frame)} < {min_rows}")
            return frame
        except Exception as exc:  # noqa: BLE001 - fallback should continue across sources
            errors.append(f"{source_name}: {exc}")
            LOGGER.warning(f"Daily source failed for {normalized}: {source_name}. Trying next source if available.")

    raise CollectorError(f"All daily sources failed for {normalized}:\n" + "\n".join(errors))


def parse_codes(codes: str | None) -> list[str]:
    """Parse comma-separated codes or load the enabled universe."""
    if not codes:
        return [item.code for item in load_universe(enabled_only=True)]
    return [normalize_code(code.strip()) for code in codes.split(",") if code.strip()]


def fetch_daily_panel(
    codes: list[str],
    start: str,
    end: str,
    adjust: str,
    source: str,
    output_dir: Path,
    continue_on_error: bool = True,
    min_rows: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch daily data for multiple ETFs and save per-code parquet files."""
    lookup = universe_lookup(enabled_only=False)
    required_fields = load_project_configs()["data_source"]["historical_daily"]["required_fields"]
    by_code_dir = ensure_directory(output_dir / "by_code")

    frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, str | int]] = []
    for code in codes:
        normalized = normalize_code(code)
        try:
            frame = fetch_one_daily(
                code=normalized,
                start=start,
                end=end,
                adjust=adjust,
                source=source,
                lookup=lookup,
                min_rows=min_rows,
            )
            validate_required_fields(frame, required_fields=required_fields, context=f"daily data {normalized}")
            write_parquet(frame, by_code_dir / f"{normalized.replace('.', '_')}.parquet")
            frames.append(frame)
            summary_rows.append(
                {
                    "code": normalized,
                    "status": "ok",
                    "source": str(frame["source"].iloc[0]),
                    "rows": len(frame),
                    "error": "",
                }
            )
            print(f"daily data ok: {normalized} rows={len(frame)} source={frame['source'].iloc[0]}")
        except Exception as exc:  # noqa: BLE001 - collect failures into summary
            cached_frame = load_cached_code_frame(output_dir, normalized, min_rows=min_rows)
            if cached_frame is not None:
                frames.append(cached_frame)
                summary_rows.append(
                    {
                        "code": normalized,
                        "status": "cached_fallback",
                        "source": "cached",
                        "rows": len(cached_frame),
                        "error": "network fetch failed; preserved existing cached daily data",
                    }
                )
                print(f"daily data cached fallback: {normalized} rows={len(cached_frame)}")
                continue
            summary_rows.append(
                {
                    "code": normalized,
                    "status": "failed",
                    "source": "",
                    "rows": 0,
                    "error": str(exc),
                }
            )
            print(f"daily data failed: {normalized} error={exc}")
            if not continue_on_error:
                raise

    if not frames:
        raise CollectorError("No daily ETF data was collected.")

    panel = pd.concat(frames, ignore_index=True).sort_values(["code", "datetime"]).reset_index(drop=True)
    summary = pd.DataFrame(summary_rows)
    return panel, summary


def load_cached_code_frame(output_dir: Path, code: str, min_rows: int) -> pd.DataFrame | None:
    """Load a cached per-code daily parquet if it is still usable."""
    normalized = normalize_code(code)
    path = output_dir / "by_code" / f"{normalized.replace('.', '_')}.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if frame.empty or "code" not in frame.columns:
        return None
    frame["code"] = frame["code"].map(normalize_code)
    frame = frame.loc[frame["code"].eq(normalized)].copy()
    if len(frame) < min_rows:
        return None
    return frame.sort_values(["code", "datetime"]).reset_index(drop=True)


def load_cached_daily_panel(output_dir: Path, codes: list[str], min_rows: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Load cached daily panel when it already covers requested codes."""
    panel_path = output_dir / "daily_panel.parquet"
    if not panel_path.exists():
        return None
    panel = pd.read_parquet(panel_path)
    if panel.empty or "code" not in panel.columns:
        return None
    panel["code"] = panel["code"].map(normalize_code)
    requested = set(map(normalize_code, codes))
    counts = panel.loc[panel["code"].isin(requested)].groupby("code").size()
    if requested - set(counts.index):
        return None
    if (counts < min_rows).any():
        return None
    cached = panel.loc[panel["code"].isin(requested)].copy()
    summary = pd.DataFrame(
        [
            {
                "code": code,
                "status": "cached",
                "source": ",".join(sorted(cached.loc[cached["code"].eq(code), "source"].dropna().astype(str).unique())),
                "rows": int(counts.loc[code]),
                "error": "",
            }
            for code in sorted(requested)
        ]
    )
    return cached.sort_values(["code", "datetime"]).reset_index(drop=True), summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    configs = load_project_configs()
    historical_config = configs["data_source"].get("historical_daily", {})

    parser = argparse.ArgumentParser(description="Fetch ETF historical daily data.")
    parser.add_argument("--start", default=historical_config.get("start_date", "2021-01-01"))
    parser.add_argument("--end", default=historical_config.get("end_date", "auto"))
    parser.add_argument("--codes", default=None, help="Comma-separated ETF codes. Defaults to enabled universe.")
    parser.add_argument("--source", choices=["auto", "akshare", "baostock", "tushare"], default="auto")
    parser.add_argument("--adjust", default="", choices=["", "qfq", "hfq"], help="Adjustment: empty, qfq, or hfq.")
    parser.add_argument("--output-dir", default=historical_config.get("output_dir", "data/raw/daily"))
    parser.add_argument("--fail-fast", action="store_true", help="Stop when one ETF fails.")
    parser.add_argument("--limit", type=int, default=None, help="Optional first N codes for smoke tests.")
    parser.add_argument("--min-rows", type=int, default=200, help="Minimum rows required per ETF to avoid weak fallback data.")
    parser.add_argument("--force", action="store_true", help="Ignore local cache and fetch from network sources.")
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args()

    start = format_yyyymmdd(args.start)
    end = format_yyyymmdd(resolve_end_date(args.end))
    codes = parse_codes(args.codes)
    if args.limit is not None:
        codes = codes[: args.limit]

    output_dir = ensure_directory(PROJECT_ROOT / Path(args.output_dir))
    cached = None if args.force else load_cached_daily_panel(output_dir, codes=codes, min_rows=args.min_rows)
    if cached is not None:
        panel, summary = cached
        print("using cached daily panel")
    else:
        panel, summary = fetch_daily_panel(
            codes=codes,
            start=start,
            end=end,
            adjust=args.adjust,
            source=args.source,
            output_dir=output_dir,
            continue_on_error=not args.fail_fast,
            min_rows=args.min_rows,
        )
        if summary["status"].eq("failed").any():
            recovered_frames = []
            recovered_codes: set[str] = set()
            for code in summary.loc[summary["status"].eq("failed"), "code"]:
                cached_frame = load_cached_code_frame(output_dir, str(code), min_rows=args.min_rows)
                if cached_frame is not None:
                    recovered_frames.append(cached_frame)
                    recovered_codes.add(str(code))
            if recovered_frames:
                panel = pd.concat(
                    [
                        panel.loc[~panel["code"].map(normalize_code).isin(recovered_codes)],
                        *recovered_frames,
                    ],
                    ignore_index=True,
                ).sort_values(["code", "datetime"]).reset_index(drop=True)
                summary.loc[summary["code"].isin(recovered_codes), "status"] = "cached_fallback"
                summary.loc[summary["code"].isin(recovered_codes), "source"] = "cached"
                summary.loc[summary["code"].isin(recovered_codes), "rows"] = summary.loc[
                    summary["code"].isin(recovered_codes), "code"
                ].map(lambda code: int((panel["code"].map(normalize_code) == normalize_code(str(code))).sum()))
                summary.loc[summary["code"].isin(recovered_codes), "error"] = (
                    "network fetch failed; preserved existing cached daily data"
                )
                print(f"recovered failed codes from cache: {len(recovered_codes)}")
            unresolved = set(summary.loc[summary["status"].eq("failed"), "code"])
            if unresolved:
                raise CollectorError(
                    "Daily refresh has unresolved failed codes and will not overwrite the daily panel: "
                    + ", ".join(sorted(unresolved))
                )

    panel_path = write_parquet(panel, output_dir / "daily_panel.parquet")
    summary_path = write_csv(summary, output_dir / "fetch_summary.csv")

    print(f"daily panel saved: {panel_path}")
    print(f"fetch summary saved: {summary_path}")
    print(f"rows: {len(panel)}")
    successful = summary["status"].isin(["ok", "cached", "cached_fallback"]).sum()
    print(f"codes ok: {successful} / {len(summary)}")


if __name__ == "__main__":
    main()
