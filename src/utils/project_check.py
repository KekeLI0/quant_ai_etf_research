"""Minimal project structure smoke test for Milestone 1."""

from __future__ import annotations

from pathlib import Path

from src.utils.config import load_project_configs
from src.utils.paths import PROJECT_ROOT, REQUIRED_DIRECTORIES, ensure_required_directories


REQUIRED_FILES = [
    "requirements.txt",
    "environment.yml",
    ".env.example",
    ".gitignore",
    "README.md",
    "configs/universe.yaml",
    "configs/data_source.yaml",
    "configs/strategy.yaml",
    "configs/path.yaml",
    "src/__init__.py",
    "src/utils/__init__.py",
    "src/utils/config.py",
    "src/utils/logger.py",
    "src/utils/paths.py",
    "src/utils/date_utils.py",
    "src/utils/project_check.py",
    "src/data_collector/code_mapper.py",
    "src/data_collector/common.py",
    "src/data_collector/fetch_trade_calendar.py",
    "src/data_collector/fetch_daily_data.py",
    "src/data_collector/fetch_realtime_snapshot.py",
    "src/data_cleaning/build_clean_panel.py",
    "src/data_cleaning/validate_data_quality.py",
    "src/feature_engineering/build_factors.py",
    "src/labeling/build_labels.py",
    "src/modeling/build_dataset.py",
    "src/modeling/common.py",
    "src/modeling/train_baselines.py",
    "src/modeling/train_lightgbm.py",
    "src/modeling/predict.py",
    "src/factor_analysis/run_factor_analysis.py",
    "src/backtest/run_backtest.py",
    "src/backtest/cost_sensitivity.py",
    "src/paper_trading/signal_engine.py",
    "src/paper_trading/portfolio_state.py",
    "src/paper_trading/run_paper_trading.py",
]

PACKAGE_INIT_FILES = [
    "src/data_collector/__init__.py",
    "src/data_cleaning/__init__.py",
    "src/feature_engineering/__init__.py",
    "src/labeling/__init__.py",
    "src/modeling/__init__.py",
    "src/factor_analysis/__init__.py",
    "src/backtest/__init__.py",
    "src/paper_trading/__init__.py",
]


def _missing_paths(paths: list[str]) -> list[Path]:
    return [PROJECT_ROOT / path for path in paths if not (PROJECT_ROOT / path).exists()]


def check_project_structure() -> None:
    """Validate directories and required Milestone 1 files."""
    ensure_required_directories()

    missing_directories = _missing_paths(REQUIRED_DIRECTORIES)
    missing_files = _missing_paths(REQUIRED_FILES + PACKAGE_INIT_FILES)

    if missing_directories or missing_files:
        details = [str(path) for path in missing_directories + missing_files]
        raise FileNotFoundError("Project check failed. Missing paths:\n" + "\n".join(details))

    print("project structure ok")


def check_configs() -> None:
    """Load YAML configs and validate the key Milestone 1 fields."""
    configs = load_project_configs()

    universe = configs["universe"].get("universe", [])
    if not universe:
        raise ValueError("configs/universe.yaml must contain at least one ETF.")

    env_name = None
    environment_file = PROJECT_ROOT / "environment.yml"
    for line in environment_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("name:"):
            env_name = line.split(":", maxsplit=1)[1].strip()
            break
    if env_name != "ai_quant":
        raise ValueError("environment.yml must use `name: ai_quant`.")

    token_var = (
        configs["data_source"]
        .get("trade_calendar", {})
        .get("token_env_var")
    )
    if token_var != "TUSHARE_TOKEN":
        raise ValueError("Tushare token must be read from TUSHARE_TOKEN.")

    print("config loaded ok")


def check_data_directories() -> None:
    """Ensure data output directories exist."""
    data_directories = [
        "data/raw",
        "data/clean",
        "data/features",
        "data/labels",
        "data/model",
        "data/predictions",
        "data/realtime",
        "data/backtest",
        "data/paper_trading",
    ]
    missing = _missing_paths(data_directories)
    if missing:
        raise FileNotFoundError("Missing data directories:\n" + "\n".join(str(path) for path in missing))

    print("data directories ok")


def main() -> None:
    """Run all Milestone 1 checks."""
    check_project_structure()
    check_configs()
    check_data_directories()


if __name__ == "__main__":
    main()
