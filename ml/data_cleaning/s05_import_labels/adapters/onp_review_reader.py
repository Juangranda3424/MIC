"""Adapter: read one ``s05r_review import`` version folder into an OnpReview."""

from __future__ import annotations

from pathlib import Path

from ...common.csv_io import read_rows
from ..domain.onp_review import BOX_COLUMNS, STATUS_COLUMNS, OnpReview, parse_onp_review

STATUS_FILE, BOXES_FILE = "review_status.csv", "reviewed_boxes.csv"


def read_onp_review(folder: Path) -> OnpReview:
    """Return the ONP review in ``folder`` (``review_status.csv`` + ``reviewed_boxes.csv``).

    Raises:
        OSError: A file cannot be read.
        ValueError: A required column is missing or the review is invalid.
    """
    status = read_rows(folder / STATUS_FILE, STATUS_COLUMNS, "onp review status")
    boxes = read_rows(folder / BOXES_FILE, BOX_COLUMNS, "onp reviewed boxes")
    return parse_onp_review(status, boxes, str(folder))
