"""Validate clean daily data and realtime snapshot coverage."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_collector.common import write_csv
from src.utils.paths import PROJECT_ROOT, ensure_directory


REQUIRED_CLEAN_FIELDS = ["datetime", "code", "open", "high", "low", "close", "volume", "amount", "source"]


def read_clean_panel(path: str | Path) -> pd.DataFrame:
    """Read the clean daily panel."""
    panel_path = Path(path)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Clean panel not found: {panel_path}. Run `python -m src.data_cleaning.build_clean_panel` first."
        )
    panel = pd.read_parquet(panel_path)
    panel["datetime"] = pd.to_datetime(panel["datetime"]).dt.normalize()
    return panel


def load_calendar_dates(path: str | Path | None, panel: pd.DataFrame) -> pd.DatetimeIndex:
    """Load open trading days when available; otherwise use panel dates."""
    if path is None:
        return pd.DatetimeIndex(sorted(panel["datetime"].dropna().unique()))
    calendar_path = Path(path)
    if not calendar_path.is_absolute():
        calendar_path = PROJECT_ROOT / calendar_path
    if not calendar_path.exists():
        return pd.DatetimeIndex(sorted(panel["datetime"].dropna().unique()))

    calendar = pd.read_parquet(calendar_path)
    if "is_open" in calendar.columns:
        calendar = calendar.loc[pd.to_numeric(calendar["is_open"], errors="coerce").fillna(0).astype(int).eq(1)]
    date_col = "datetime" if "datetime" in calendar.columns else "cal_date"
    dates = pd.to_datetime(calendar[date_col]).dt.normalize()
    min_date = panel["datetime"].min()
    max_date = panel["datetime"].max()
    return pd.DatetimeIndex(sorted(dates.loc[dates.between(min_date, max_date)].dropna().unique()))


def build_missing_summary(panel: pd.DataFrame, calendar_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Summarize missing dates and sample availability by ETF."""
    rows = []
    all_dates = set(calendar_dates)
    for code, group in panel.groupby("code"):
        available = set(pd.to_datetime(group["datetime"]).dt.normalize())
        missing = sorted(all_dates - available)
        rows.append(
            {
                "code": code,
                "name": group["name"].iloc[0] if "name" in group.columns else "",
                "category": group["category"].iloc[0] if "category" in group.columns else "",
                "start_date": group["datetime"].min().strftime("%Y-%m-%d"),
                "end_date": group["datetime"].max().strftime("%Y-%m-%d"),
                "available_rows": len(group),
                "expected_rows": len(all_dates),
                "missing_rows": len(missing),
                "coverage": len(group) / len(all_dates) if all_dates else 0.0,
                "first_missing_dates": ";".join(date.strftime("%Y-%m-%d") for date in missing[:10]),
            }
        )
    return pd.DataFrame(rows).sort_values(["coverage", "code"]).reset_index(drop=True)


def build_anomaly_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Build row-level anomaly records."""
    checks = pd.DataFrame(index=panel.index)
    checks["missing_required"] = panel[REQUIRED_CLEAN_FIELDS].isna().any(axis=1)
    checks["invalid_ohlc"] = ~(
        panel["high"].ge(panel[["open", "close", "low"]].max(axis=1))
        & panel["low"].le(panel[["open", "close", "high"]].min(axis=1))
        & panel[["open", "high", "low", "close"]].gt(0).all(axis=1)
    )
    checks["duplicate_code_datetime"] = panel.duplicated(["code", "datetime"], keep=False)
    checks["negative_volume_amount"] = panel[["volume", "amount"]].lt(0).any(axis=1)

    rows = []
    for check_name in checks.columns:
        bad = panel.loc[checks[check_name], ["datetime", "code", "name", "open", "high", "low", "close", "volume", "amount"]].copy()
        if bad.empty:
            continue
        bad["anomaly_type"] = check_name
        rows.append(bad)

    if not rows:
        return pd.DataFrame(columns=["datetime", "code", "name", "anomaly_type"])

    anomalies = pd.concat(rows, ignore_index=True)
    anomalies["datetime"] = pd.to_datetime(anomalies["datetime"]).dt.strftime("%Y-%m-%d")
    return anomalies.sort_values(["anomaly_type", "code", "datetime"]).reset_index(drop=True)


def build_realtime_coverage(realtime_dir: str | Path) -> pd.DataFrame:
    """Summarize local realtime snapshot coverage if snapshots exist."""
    directory = Path(realtime_dir)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    files = sorted((directory / "snapshots").glob("*/*.parquet")) if (directory / "snapshots").exists() else []
    if not files:
        return pd.DataFrame(
            [
                {
                    "snapshot_date": "",
                    "snapshot_count": 0,
                    "code_count_min": 0,
                    "code_count_max": 0,
                    "first_capture_time": "",
                    "last_capture_time": "",
                    "note": "no realtime snapshots found",
                }
            ]
        )

    frames = []
    for path in files:
        frame = pd.read_parquet(path)
        frame["snapshot_file"] = str(path)
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["capture_time"] = pd.to_datetime(panel["capture_time"])
    panel["snapshot_date"] = panel["capture_time"].dt.strftime("%Y-%m-%d")
    per_snapshot = panel.groupby(["snapshot_file", "snapshot_date"]).agg(
        capture_time=("capture_time", "first"),
        code_count=("code", "nunique"),
    ).reset_index()
    summary = per_snapshot.groupby("snapshot_date").agg(
        snapshot_count=("snapshot_file", "size"),
        code_count_min=("code_count", "min"),
        code_count_max=("code_count", "max"),
        first_capture_time=("capture_time", "min"),
        last_capture_time=("capture_time", "max"),
    ).reset_index()
    summary["first_capture_time"] = summary["first_capture_time"].astype(str)
    summary["last_capture_time"] = summary["last_capture_time"].astype(str)
    summary["note"] = ""
    return summary


def write_markdown_report(
    panel: pd.DataFrame,
    missing_summary: pd.DataFrame,
    anomalies: pd.DataFrame,
    realtime_coverage: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Write a markdown data quality report."""
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    ensure_directory(path.parent)

    missing_total = int(missing_summary["missing_rows"].sum()) if not missing_summary.empty else 0
    anomaly_total = len(anomalies)
    lines = [
        "# Data Quality Report",
        "",
        "## Summary",
        "",
        f"- Rows: {len(panel)}",
        f"- ETF count: {panel['code'].nunique()}",
        f"- Date range: {panel['datetime'].min().date()} to {panel['datetime'].max().date()}",
        f"- Total missing date rows: {missing_total}",
        f"- Row-level anomalies: {anomaly_total}",
        "",
        "## Coverage By ETF",
        "",
        missing_summary.head(20).to_markdown(index=False),
        "",
        "## Anomaly Preview",
        "",
        anomalies.head(30).to_markdown(index=False) if not anomalies.empty else "No row-level anomalies found.",
        "",
        "## Realtime Snapshot Coverage",
        "",
        realtime_coverage.head(30).to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Validate clean ETF data quality.")
    parser.add_argument("--input", default="data/clean/daily_clean_panel.parquet")
    parser.add_argument("--calendar", default="data/raw/trade_calendar.parquet")
    parser.add_argument("--realtime-dir", default="data/realtime")
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    ensure_directory("reports")

    panel = read_clean_panel(args.input)
    calendar_dates = load_calendar_dates(args.calendar, panel)
    missing_summary = build_missing_summary(panel, calendar_dates)
    anomalies = build_anomaly_table(panel)
    realtime_coverage = build_realtime_coverage(args.realtime_dir)

    missing_path = write_csv(missing_summary, PROJECT_ROOT / "reports" / "data_missing_summary.csv")
    anomaly_path = write_csv(anomalies, PROJECT_ROOT / "reports" / "data_quality_anomalies.csv")
    realtime_path = write_csv(realtime_coverage, PROJECT_ROOT / "reports" / "realtime_snapshot_coverage.csv")
    report_path = write_markdown_report(
        panel=panel,
        missing_summary=missing_summary,
        anomalies=anomalies,
        realtime_coverage=realtime_coverage,
        output_path="reports/data_quality_report.md",
    )

    print(f"data quality report saved: {report_path}")
    print(f"missing summary saved: {missing_path}")
    print(f"anomaly table saved: {anomaly_path}")
    print(f"realtime coverage saved: {realtime_path}")
    print(f"rows: {len(panel)}")
    print(f"anomalies: {len(anomalies)}")


if __name__ == "__main__":
    main()
