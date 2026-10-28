"""Adapter: load the pre-annotation config from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.config import PreannotateConfig


def load_config(path: Path) -> PreannotateConfig:
    """Load and validate the config at ``path``.

    Raises:
        OSError: The file cannot be read.
        ValueError: The file is not valid JSON (``json.JSONDecodeError``) or
            its content breaks a config rule.
    """
    return PreannotateConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
