"""Adapter: persist manifest rows as CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from ..domain.video_record import COLUMNS


def write_manifest(rows: list[dict], output: Path, columns: list[str] = COLUMNS) -> None:
    """Write manifest rows to ``output`` (parents created, ``\\n`` line endings).

    Args:
        rows: Row dicts keyed by ``columns``.
        output: Destination CSV path; overwritten if present.
        columns: Header; ``COLUMNS`` plus ``onp_object`` with ``--take-objects``.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
