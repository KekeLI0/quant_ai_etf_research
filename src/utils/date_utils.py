"""Date utilities shared by pipeline modules."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo


CN_TZ = ZoneInfo("Asia/Shanghai")
DATE_FORMAT_COMPACT = "%Y%m%d"
DATE_FORMAT_ISO = "%Y-%m-%d"


def today_cn() -> date:
    """Return the current date in Asia/Shanghai."""
    return datetime.now(CN_TZ).date()


def parse_date(value: str | date | datetime) -> date:
    """Parse YYYYMMDD or YYYY-MM-DD values into a date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    value = value.strip()
    for fmt in (DATE_FORMAT_COMPACT, DATE_FORMAT_ISO):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported date format: {value}. Use YYYYMMDD or YYYY-MM-DD.")


def format_yyyymmdd(value: str | date | datetime) -> str:
    """Format a supported date value as YYYYMMDD."""
    return parse_date(value).strftime(DATE_FORMAT_COMPACT)


def resolve_end_date(value: str | date | datetime = "auto") -> date:
    """Resolve an end date, using the current China date for 'auto'."""
    if isinstance(value, str) and value.lower() == "auto":
        return today_cn()
    return parse_date(value)


def is_a_share_trading_time(moment: datetime | None = None) -> bool:
    """Check whether a timestamp falls inside regular A-share trading hours."""
    current = moment.astimezone(CN_TZ) if moment else datetime.now(CN_TZ)
    current_time = current.time()
    morning = time(9, 30) <= current_time <= time(11, 30)
    afternoon = time(13, 0) <= current_time <= time(15, 0)
    return current.weekday() < 5 and (morning or afternoon)
