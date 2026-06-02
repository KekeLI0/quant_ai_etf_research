"""Configuration loading helpers.

This module intentionally never reads or logs secrets. API tokens must be read
by data source modules from environment variables when needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - exercised before env setup only
    raise ImportError(
        "PyYAML is required to load project configs. Install dependencies with "
        "`conda env create -f environment.yml` or `pip install -r requirements.txt`."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load one YAML file and return an empty dict for empty files."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return loaded


def load_project_configs() -> dict[str, dict[str, Any]]:
    """Load all Milestone 1 project configuration files."""
    config_files = {
        "universe": CONFIG_DIR / "universe.yaml",
        "data_source": CONFIG_DIR / "data_source.yaml",
        "strategy": CONFIG_DIR / "strategy.yaml",
        "path": CONFIG_DIR / "path.yaml",
    }
    return {name: load_yaml_config(path) for name, path in config_files.items()}
