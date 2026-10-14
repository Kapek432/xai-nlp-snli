"""Load non-secret project configuration from ``configs/config.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load YAML config and resolve relative paths against the project root.

    Args:
        path: Optional path to a YAML file. Defaults to ``configs/config.yaml``.

    Returns:
        Nested configuration dictionary.
    """
    config_path = path or DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    paths = config.setdefault("paths", {})
    for key, value in list(paths.items()):
        resolved = Path(value)
        if not resolved.is_absolute():
            paths[key] = str(PROJECT_ROOT / resolved)
    return config
