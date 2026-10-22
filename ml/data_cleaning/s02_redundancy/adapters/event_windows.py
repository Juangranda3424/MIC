"""Adapter: read the optional event windows CSV (``video_id,start_s,end_s``).

An event window is a time span of a video where something brief happens
(weapon drawn, gesture). Inside it the redundancy stage keeps every frame.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ...common.csv_io import read_rows

COLUMNS = ["video_id", "start_s", "end_s"]


def read_event_windows(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Return ``{video_id: [(start_s, end_s), ...]}`` with windows sorted by start.

    Raises:
        OSError: The file cannot be read.
        ValueError: A column is missing, or a row has an empty video_id, a
            non-numeric or negative time, or ``start_s > end_s`` (line named).
    """
    windows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for line, row in enumerate(read_rows(path, COLUMNS, "event windows"), start=2):
        video_id = (row["video_id"] or "").strip()
        try:
            start, end = float(row["start_s"]), float(row["end_s"])
        except (TypeError, ValueError):
            raise ValueError(
                f"event windows line {line}: start_s and end_s must be numbers") from None
        if not video_id or start < 0 or start > end:
            raise ValueError(f"event windows line {line}: need a video_id and "
                             f"0 <= start_s <= end_s, got {row}")
        windows[video_id].append((start, end))
    return {video_id: sorted(spans) for video_id, spans in windows.items()}
