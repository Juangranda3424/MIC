"""Adapter: calibration sample CSV and the flags block of extract_config.json."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

from ..domain.config import ExtractConfig


def has_judgments(path: Path) -> bool:
    """Return True when the sample CSV at ``path`` exists and any ``judgment`` is filled."""
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as fh:
        return any((row.get("judgment") or "").strip() for row in csv.DictReader(fh))


def read_sample(path: Path) -> tuple[list[str], list[dict]]:
    """Return the sample CSV header and rows (every column kept, file order).

    Raises:
        OSError: The file cannot be read.
        ValueError: ``frame_id``, ``rel_path`` or ``judgment`` is missing.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        missing = [col for col in ("frame_id", "rel_path", "judgment") if col not in columns]
        if missing:
            raise ValueError(f"calibration sample is missing columns: {', '.join(missing)}")
        return columns, list(reader)


def save_sample(rows: list[dict], path: Path, columns: list[str]) -> None:
    """Write the sample CSV atomically: a temp file in the same dir, then ``os.replace``.

    A crash mid-write leaves the previous file intact, never a half-written one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        # mkstemp creates 0600 files: keep the previous mode, or a plain 0644.
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_flags(config_path: Path, flags: dict) -> ExtractConfig:
    """Replace only the ``flags`` block of the JSON config, keeping every other value.

    The merged content is validated with ExtractConfig before writing.

    Raises:
        OSError, json.JSONDecodeError: The config cannot be read.
        ExtractError: The merged config breaks a rule (nothing is written).
    """
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["flags"] = dict(flags)
    config = ExtractConfig.from_dict(data)
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return config
