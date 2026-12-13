"""Load the YAML config once and expose it as a nested dict with attribute access."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Cfg(dict):
    """dict that also allows cfg.section.key access."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Cfg(value) if isinstance(value, dict) else value


def load_config(path: str | Path | None = None) -> Cfg:
    with open(path or DEFAULT_CONFIG) as f:
        return Cfg(yaml.safe_load(f))


def resolve(path: str | Path) -> Path:
    """Paths in the config are relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
