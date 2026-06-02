"""Shared helpers for free data source collectors."""

from __future__ import annotations

import signal
import time
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Callable, TypeVar

import pandas as pd

from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, ensure_directory


T = TypeVar("T")


class CollectorError(RuntimeError):
    """Raised when a data collection task fails in a controlled way."""


@contextmanager
def time_limit(seconds: int | float | None):
    """Raise TimeoutError if a blocking call exceeds the given seconds."""
    if seconds is None or seconds <= 0:
        yield
        return

    def _handle_timeout(signum: int, frame: FrameType | None) -> None:
        raise TimeoutError(f"Operation timed out after {seconds} seconds.")

    try:
        previous_handler = signal.signal(signal.SIGALRM, _handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
    except ValueError:
        yield
        return
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def request_policy() -> dict[str, int | float | bool]:
    """Load retry and timeout settings from configs/data_source.yaml."""
    configs = load_project_configs()
    policy = configs["data_source"].get("request_policy", {})
    return {
        "retry_times": int(policy.get("retry_times", 3)),
        "retry_sleep_seconds": float(policy.get("retry_sleep_seconds", 2)),
        "timeout_seconds": float(policy.get("timeout_seconds", 20)),
        "fail_on_empty_dataframe": bool(policy.get("fail_on_empty_dataframe", True)),
    }


def retry_call(
    func: Callable[[], T],
    operation_name: str,
    retry_times: int | None = None,
    retry_sleep_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> T:
    """Run a function with retry and timeout."""
    policy = request_policy()
    max_attempts = retry_times or int(policy["retry_times"])
    sleep_seconds = (
        retry_sleep_seconds
        if retry_sleep_seconds is not None
        else float(policy["retry_sleep_seconds"])
    )
    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else float(policy["timeout_seconds"])
    )

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with time_limit(timeout):
                return func()
        except Exception as exc:  # noqa: BLE001 - collector should wrap source errors
            last_error = exc
            if attempt < max_attempts:
                time.sleep(sleep_seconds)

    raise CollectorError(f"{operation_name} failed after {max_attempts} attempts: {last_error}") from last_error


def ensure_non_empty_dataframe(df: pd.DataFrame, context: str) -> None:
    """Validate that a data source returned rows."""
    if df is None or df.empty:
        raise CollectorError(f"{context} returned an empty dataframe.")


def validate_required_fields(df: pd.DataFrame, required_fields: list[str], context: str) -> None:
    """Validate required standardized fields."""
    missing = [field for field in required_fields if field not in df.columns]
    if missing:
        raise CollectorError(f"{context} missing required fields: {missing}")


def write_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Write a dataframe to parquet, creating parent directories first."""
    path = Path(output_path)
    ensure_directory(path.parent)
    try:
        df.to_parquet(path, index=False)
    except ImportError as exc:
        raise CollectorError("pyarrow is required for parquet output. Install project dependencies first.") from exc
    return path


def write_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Write a dataframe to csv, creating parent directories first."""
    path = Path(output_path)
    ensure_directory(path.parent)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_dotenv_safely() -> None:
    """Load .env if python-dotenv is installed, without logging secrets."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        return


def coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convert selected columns to numeric values in place."""
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df
