"""Project logger setup."""

from __future__ import annotations

import logging
import sys
from typing import Any


def get_logger(name: str = "quant_ai_etf_research") -> Any:
    """Return a configured logger without exposing environment secrets."""
    try:
        from loguru import logger

        logger.remove()
        logger.add(
            sys.stderr,
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}",
        )
        return logger.bind(module=name)
    except ImportError:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s - %(message)s",
        )
        return logging.getLogger(name)
