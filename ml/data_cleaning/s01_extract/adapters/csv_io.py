"""Adapter: read manifest.csv / split_assignment.csv and write frames_index.csv."""

from __future__ import annotations

import csv
from pathlib import Path


def read_rows(path: Path, required: list[str], name: str) -> list[dict]:
    """Read CSV rows, requiring only the columns the extract stage uses.

    Args:
        path: CSV path.
        required: Column names that must be present in the header.
        name: File label used in the error message (e.g. ``manifest``).

    Raises:
        OSError: The file cannot be read.
        ValueError: A required column is missing.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [col for col in required if col not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{name} is missing columns: {', '.join(missing)}")
        return list(reader)


def write_index(rows: list[dict], output: Path, columns: list[str]) -> None:
    """Write index rows to ``output`` (parents created, ``\\n`` line endings)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
