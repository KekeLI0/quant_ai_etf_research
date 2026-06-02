"""ETF code normalization across AkShare, Tushare, and BaoStock."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.utils.config import load_yaml_config
from src.utils.paths import project_path


@dataclass(frozen=True)
class EtfInfo:
    """One enabled ETF in the research universe."""

    code: str
    name: str
    category: str
    enabled: bool = True


def infer_exchange(code_digits: str) -> str:
    """Infer exchange suffix for common A-share ETF code patterns."""
    digits = code_digits.strip()
    if not re.fullmatch(r"\d{6}", digits):
        raise ValueError(f"ETF code must contain six digits: {code_digits}")
    if digits.startswith("5") or digits.startswith("6"):
        return "SH"
    if digits.startswith(("0", "1", "2", "3")):
        return "SZ"
    raise ValueError(f"Cannot infer exchange for ETF code: {code_digits}")


def normalize_code(raw_code: str | int) -> str:
    """Normalize code to Tushare-style `510300.SH` or `159915.SZ`."""
    code = str(raw_code).strip().upper()
    code = code.replace("-", ".").replace("_", ".")

    patterns = [
        r"^(?P<digits>\d{6})\.(?P<exchange>SH|SZ)$",
        r"^(?P<exchange>SH|SZ)\.(?P<digits>\d{6})$",
        r"^(?P<exchange>SH|SZ)(?P<digits>\d{6})$",
        r"^(?P<digits>\d{6})(?P<exchange>SH|SZ)$",
        r"^(?P<digits>\d{6})$",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, code)
        if match:
            digits = match.group("digits")
            exchange = match.groupdict().get("exchange") or infer_exchange(digits)
            return f"{digits}.{exchange}"

    raise ValueError(f"Unsupported ETF code format: {raw_code}")


def to_akshare_symbol(code: str | int) -> str:
    """Convert a normalized code to AkShare ETF symbol format."""
    return normalize_code(code).split(".", maxsplit=1)[0]


def to_tushare_code(code: str | int) -> str:
    """Convert any supported format to Tushare ts_code format."""
    return normalize_code(code)


def to_baostock_code(code: str | int) -> str:
    """Convert any supported format to BaoStock code format, e.g. sh.510300."""
    normalized = normalize_code(code)
    digits, exchange = normalized.split(".", maxsplit=1)
    return f"{exchange.lower()}.{digits}"


def from_baostock_code(code: str) -> str:
    """Convert BaoStock code format to normalized code."""
    return normalize_code(code)


def load_universe(enabled_only: bool = True) -> list[EtfInfo]:
    """Load ETF universe entries from configs/universe.yaml."""
    config = load_yaml_config(project_path("configs", "universe.yaml"))
    items = config.get("universe", [])
    universe: list[EtfInfo] = []
    for item in items:
        enabled = bool(item.get("enabled", True))
        if enabled_only and not enabled:
            continue
        universe.append(
            EtfInfo(
                code=normalize_code(item["code"]),
                name=str(item.get("name", "")),
                category=str(item.get("category", "")),
                enabled=enabled,
            )
        )
    return universe


def universe_lookup(enabled_only: bool = True) -> dict[str, EtfInfo]:
    """Return universe metadata keyed by normalized code."""
    return {item.code: item for item in load_universe(enabled_only=enabled_only)}
