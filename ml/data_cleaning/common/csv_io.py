"""Shared CSV helpers: read with required columns, write atomically."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    """Return the CSV header and rows (every column kept, file order).

    Raises:
        OSError: The file cannot be read.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def read_rows(path: Path, required: list[str], name: str) -> list[dict]:
    """Read CSV rows, requiring only the columns the caller uses.

    Args:
        path: CSV path.
        required: Column names that must be present in the header.
        name: File label used in the error message (e.g. ``frames index``).

    Raises:
        OSError: The file cannot be read.
        ValueError: A required column is missing.
    """
    columns, rows = read_table(path)
    missing = [col for col in required if col not in columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")
    return rows


def write_rows_atomic(rows: list[dict], path: Path, columns: list[str]) -> None:
    """Write a CSV atomically: a temp file in the same dir, then ``os.replace``.

    A crash mid-write leaves the previous file intact, never a half-written
    one. Parents are created; line endings are ``\\n``; an existing file keeps
    its permission bits (new files get 0644).

    Raises:
        OSError: The file cannot be written.
        ValueError: A row holds a key outside ``columns``.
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
