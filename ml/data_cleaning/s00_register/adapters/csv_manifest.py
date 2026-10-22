"""Adapter: persist manifest rows as CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from ..domain.video_record import COLUMNS


def write_manifest(rows: list[dict], output: Path) -> None:
    """Write manifest rows to ``output`` (parents created, ``\\n`` line endings).

    Args:
        rows: Row dicts keyed by ``COLUMNS``.
        output: Destination CSV path; overwritten if present.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
