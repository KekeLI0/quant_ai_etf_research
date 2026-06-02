"""Path helpers for Mac local and optional HPC2 offline runs."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_DIRECTORIES = [
    "configs",
    "data/raw",
    "data/clean",
    "data/features",
    "data/labels",
    "data/model",
    "data/predictions",
    "data/realtime",
    "data/backtest",
    "data/paper_trading",
    "models",
    "src",
    "src/data_collector",
    "src/data_cleaning",
    "src/feature_engineering",
    "src/labeling",
    "src/modeling",
    "src/factor_analysis",
    "src/backtest",
    "src/paper_trading",
    "src/utils",
    "dashboard",
    "notebooks",
    "reports",
    "scripts",
]


def project_path(*parts: str) -> Path:
    """Build an absolute path under the project root."""
    return PROJECT_ROOT.joinpath(*parts)


def ensure_directory(path: str | Path) -> Path:
    """Create a directory when missing and return it as a Path."""
    directory = Path(path)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_required_directories() -> list[Path]:
    """Create all standard project directories."""
    return [ensure_directory(directory) for directory in REQUIRED_DIRECTORIES]


def is_hpc2_path(path: str | Path | None = None) -> bool:
    """Return whether a path appears to live on the configured HPC2 mount."""
    target = Path(path) if path is not None else PROJECT_ROOT
    return str(target).startswith("/hpc2hdd/home/kli800/")
