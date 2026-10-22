"""Adapter: load the extract config from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.config import ExtractConfig


def load_config(path: Path) -> ExtractConfig:
    """Load and validate the config at ``path``.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: The file is not valid JSON.
        ExtractError: The content breaks a config rule.
    """
    return ExtractConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
