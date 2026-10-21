"""Adapter: load and save the split config as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.config import SplitConfig


def load_config(path: Path) -> SplitConfig:
    """Load and validate the config at ``path``.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: The file is not valid JSON.
        SplitError: The content breaks a config rule.
    """
    return SplitConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_config(config: SplitConfig, path: Path) -> None:
    """Write ``config`` to ``path`` as stable, indented JSON (diff-friendly)."""
    path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
