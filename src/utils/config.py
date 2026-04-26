"""
src/utils/config.py
-------------------
Config loader — reads config.yaml and returns a plain dict.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load and return the YAML config file as a dict.
    Raises FileNotFoundError if path doesn't exist.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info(
        "Loaded config v%s from %s",
        cfg.get("config_version", "unknown"),
        config_path,
    )
    return cfg
