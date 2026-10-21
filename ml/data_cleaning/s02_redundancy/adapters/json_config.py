"""Adapter: load the redundancy config from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.config import RedundancyConfig


def load_config(path: Path) -> RedundancyConfig:
    """Load and validate the config at ``path``.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: The file is not valid JSON.
        RedundancyError: The content breaks a config rule.
    """
    return RedundancyConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
