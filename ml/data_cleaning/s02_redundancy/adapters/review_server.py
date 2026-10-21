"""Adapter: the pair review store and server (local page, 127.0.0.1 only).

The HTTP handling lives in ``common/review_server.py``; this module says what
a review item is (a redundant frame and its representative), which images may
be served (only frames of the review, only inside the frames dir) and how a
judgment is saved (atomic CSV write, other columns and row order untouched).
"""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from ...common import review_server
from ...common.csv_io import read_rows, read_table, write_rows_atomic
from ..application.review import review_items
from ..domain.review import REVIEW_COLUMNS, apply_judgment

PAGE = Path(__file__).with_name("review_page.html")


def read_review(path: Path) -> tuple[list[str], list[dict]]:
    """Return the review CSV header and rows.

    Raises:
        OSError: The file cannot be read.
        ValueError: A review column is missing.
    """
    columns, rows = read_table(path)
    missing = [col for col in REVIEW_COLUMNS if col not in columns]
    if missing:
        raise ValueError(f"redundancy review is missing columns: {', '.join(missing)}")
    return columns, rows


class PairReviewStore:
    """Review CSV access for the server; writes are serialized with a lock.

    The review CSV is re-read on every request so the file on disk stays the
    single source of truth. ``rel_path`` per frame comes from frames_index.csv,
    read once.
    """

    def __init__(self, review_path: Path, frames_index: Path, frames_dir: Path):
        self.review_path = review_path
        self.frames_dir = frames_dir
        rows = read_rows(frames_index, ["frame_id", "rel_path"], "frames index")
        self._rel_paths = {row["frame_id"]: row["rel_path"] for row in rows}
        self._lock = threading.Lock()

    def items(self) -> list[dict]:
        return review_items(read_review(self.review_path)[1])

    def image_path(self, image_id: str) -> Path | None:
        """Return a frame of the review, or None when unknown, missing or outside the dir."""
        rows = read_review(self.review_path)[1]
        if not any(image_id in (row["frame_id"], row["representative_frame_id"])
                   for row in rows):
            return None
        rel = self._rel_paths.get(image_id)
        return None if rel is None else review_server.resolve_inside(self.frames_dir, rel)

    def set_judgment(self, payload: dict) -> dict:
        """Validate, apply and save one ``{pair_id, judgment}``; return the stored value.

        Raises:
            RedundancyError: Unknown pair, non-string fields or invalid judgment.
        """
        pair_id = payload.get("pair_id")
        with self._lock:
            columns, rows = read_review(self.review_path)
            updated, value = apply_judgment(rows, pair_id, payload.get("judgment"))
            write_rows_atomic(updated, self.review_path, columns)
        return {"pair_id": pair_id, "judgment": value}


def make_server(store: PairReviewStore, port: int = 8765) -> ThreadingHTTPServer:
    """Build (not start) the review server on 127.0.0.1; ``port=0`` picks a free port.

    Raises:
        OSError: The port cannot be bound.
    """
    return review_server.make_server(store, PAGE, port=port)
