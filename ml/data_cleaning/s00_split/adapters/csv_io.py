"""Adapter: read manifest.csv and write split_assignment.csv."""

from __future__ import annotations

import csv
from pathlib import Path

from ..domain.assignment import OUTPUT_COLUMNS


def read_manifest(path: Path, required: list[str]) -> list[dict]:
    """Read manifest rows, requiring only the columns the split stage uses.

    Args:
        path: manifest.csv path.
        required: Column names that must be present in the header.

    Returns:
        Rows as dicts.

    Raises:
        ValueError: A required column is missing.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [col for col in required if col not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest is missing columns: {', '.join(missing)}")
        return list(reader)


def write_assignment(rows: list[dict], output: Path) -> None:
    """Write assigned rows to ``output`` (parents created, ``\\n`` line endings)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
