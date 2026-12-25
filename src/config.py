"""Configuration loading and portable repository path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and attach resolved Path objects."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    paths = cfg.setdefault("paths", {})
    for key in ("sample_raw_csv", "full_raw_csv", "processed_dir", "artifacts_dir"):
        if key in paths:
            p = Path(paths[key])
            paths[key] = p if p.is_absolute() else (REPO_ROOT / p)

    paths["processed_dir"].mkdir(parents=True, exist_ok=True)
    paths["artifacts_dir"].mkdir(parents=True, exist_ok=True)
    return cfg
