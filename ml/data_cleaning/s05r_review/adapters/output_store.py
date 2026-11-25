"""Adapter: the versioned output folders of ``export`` and ``import``.

A version is first built in a hidden staging folder beside it and then moved
into place, so a failed run leaves no partial version and ``--overwrite``
leaves no stale file from the previous run (e.g. a batch that no longer
exists). A version that already exists is never replaced without
``overwrite``, and the output may not sit inside a protected input folder
(the frames dir for ``export``, the batches dir for ``import``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ...common.csv_io import write_rows_atomic

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
META_FILE = "meta.json"
# export
LABELS_FILE, BATCHES_FILE, INSTRUCTIONS_FILE = "labels.json", "batches.csv", "HOW_TO_REVIEW.md"
IMAGES_DIR, INSTANCES_FILE = "images", "annotations/instances_default.json"
# import
BOXES_FILE, STATUS_FILE = "reviewed_boxes.csv", "review_status.csv"


def version_dir(output_dir: Path, version: str, protected: Path, protected_name: str,
                overwrite: bool) -> Path:
    """Return ``output_dir / version`` after the safety checks.

    Raises:
        ValueError: Bad version name, output inside ``protected``, or the
            version exists and ``overwrite`` is False.
    """
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"invalid version {version!r}: use letters, digits, '.', '_' or '-'")
    target = (output_dir / version).resolve()
    if target.is_relative_to(protected.resolve()):
        raise ValueError(f"output {target} is inside the {protected_name} {protected.resolve()}; "
                         "choose another --output-dir")
    if target.exists() and not overwrite:
        raise ValueError(f"version {target} already exists; pass --overwrite to replace it "
                         "or choose another --version")
    return target


def write_export(target: Path, batches: list[tuple[str, list[tuple[Path, str]], dict]],
                 labels: list[dict], rows: list[dict], columns: list[str], meta: dict,
                 instructions: str) -> None:
    """Write one export version.

    Args:
        target: The version folder (from ``version_dir``).
        batches: ``(batch_id, [(source image, file name), ...], COCO document)``.
        labels: ``labels.json`` content.
        rows, columns: ``batches.csv`` rows and header.
        meta: ``meta.json`` content.
        instructions: ``HOW_TO_REVIEW.md`` text.

    Raises:
        OSError: A file cannot be copied or written.
    """
    with _staged(target) as stage:
        for batch_id, images, coco in batches:
            image_dir = stage / batch_id / IMAGES_DIR
            image_dir.mkdir(parents=True)
            for source, name in images:
                shutil.copyfile(source, image_dir / name)
            write_json(coco, stage / batch_id / INSTANCES_FILE)
        write_json(labels, stage / LABELS_FILE)
        write_rows_atomic(rows, stage / BATCHES_FILE, columns)
        write_json(meta, stage / META_FILE)
        (stage / INSTRUCTIONS_FILE).write_text(instructions, encoding="utf-8")


def write_import(target: Path, boxes: list[dict], box_columns: list[str], status: list[dict],
                 status_columns: list[str], meta: dict) -> None:
    """Write one import version: ``reviewed_boxes.csv``, ``review_status.csv``, ``meta.json``.

    Raises:
        OSError: A file cannot be written.
    """
    with _staged(target) as stage:
        write_rows_atomic(boxes, stage / BOXES_FILE, box_columns)
        write_rows_atomic(status, stage / STATUS_FILE, status_columns)
        write_json(meta, stage / META_FILE)


def write_json(data, path: Path) -> None:
    """Write ``data`` as indented JSON (parents created, 0644)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.chmod(path, 0o644)


@contextmanager
def _staged(target: Path) -> Iterator[Path]:
    """Yield a staging folder beside ``target``; on success it replaces ``target``.

    On any error the staging folder is removed and ``target`` is untouched.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".staging", dir=target.parent))
    try:
        yield stage
        os.chmod(stage, 0o755)
        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
