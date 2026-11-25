"""Read the s05a and s05r versions, measure recall, and shape the summary and the meta."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ...common.csv_io import read_rows
from ..domain.recall import DECISIONS, RecallInputs, RecallParams, RecallResult

PROPOSAL_COLUMNS = ["proposal_id", "frame_id", "object", "detector", "x_min", "y_min", "width",
                    "height", "img_width", "img_height"]
FRAME_COLUMNS = ["frame_id", "width", "height", "status"]
BOX_COLUMNS = ["frame_id", "object", "x_min", "y_min", "width", "height", "img_width",
               "img_height"]
STATUS_COLUMNS = ["frame_id", "reviewed"]
STAGE = "s06b_detector_recall"


def read_inputs(proposals_dir: Path, reviewed_dir: Path) -> RecallInputs:
    """Read ``proposals.csv`` + ``frames.csv`` (s05a) and ``reviewed_boxes.csv`` +
    ``review_status.csv`` (s05r import).

    Raises:
        OSError: A CSV cannot be read.
        ValueError: A required column is missing.
    """
    return RecallInputs(
        read_rows(proposals_dir / "proposals.csv", PROPOSAL_COLUMNS, "proposals"),
        read_rows(proposals_dir / "frames.csv", FRAME_COLUMNS, "proposal frames"),
        read_rows(reviewed_dir / "reviewed_boxes.csv", BOX_COLUMNS, "reviewed boxes"),
        read_rows(reviewed_dir / "review_status.csv", STATUS_COLUMNS, "review status"))


def summary_lines(result: RecallResult, params: RecallParams) -> list[str]:
    """One line per object, then the ``sam3`` object list ready for the s05a config."""
    lines = [f"{r['object']}: {r['decision']} ({r['sample_frames']} of {params.sample_size} "
             f"frames, {r['instances']} instances, {r['detected']} detected, "
             f"recall {r['recall'] or 'n/a'})" for r in result.rows]
    objects = json.dumps(result.sam3_objects) if result.sam3_objects else "none"
    lines.append(f"sam3 objects: {objects}")
    return lines


def build_meta(result: RecallResult, params: RecallParams, version: str, proposals_dir: Path,
               reviewed_dir: Path) -> dict:
    """Return the ``meta.json`` payload."""
    return {"stage": STAGE, "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "inputs": {"proposals": str(proposals_dir.resolve()),
                       "reviewed": str(reviewed_dir.resolve())},
            "parameters": {"detector": params.detector, "sample_size": params.sample_size,
                           "threshold": params.threshold, "iou": params.iou},
            "decisions": list(DECISIONS), "counts": result.counts,
            "sam3_objects": result.sam3_objects, "samples": result.samples}
