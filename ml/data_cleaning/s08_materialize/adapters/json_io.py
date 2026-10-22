"""Adapter: the materialize config (JSON in) and the leakage report (JSON out, atomic)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..domain.config import MaterializeConfig


def load_config(path: Path) -> MaterializeConfig:
    """Load and validate the config.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: Not valid JSON.
        MaterializeError: The content breaks a config rule.
    """
    return MaterializeConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def write_json_atomic(path: Path, data: dict) -> None:
    """Write ``data`` as indented JSON atomically (temp file, then ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
