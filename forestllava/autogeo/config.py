"""YAML configuration loader for AutoGeo runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .schema import config_fingerprint


def load_config(path: str) -> dict[str, Any]:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for section in ("paths", "provider", "protocol", "evaluation"):
        if not isinstance(data.get(section), dict):
            raise RuntimeError(f"AutoGeo config misses mapping section: {section}")
    data["config_path"] = str(config_path.resolve())
    data["config_fingerprint"] = config_fingerprint(data)
    return data
