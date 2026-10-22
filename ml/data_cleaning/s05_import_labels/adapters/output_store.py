"""Adapter: the versioned output folder ``<output-dir>/<version>/`` (frames.csv, boxes.csv, meta.json).

A version that already exists is never replaced without ``overwrite``, and the
output folder may not sit inside the raw input root.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from ...common.csv_io import write_rows_atomic

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
FRAMES_FILE, BOXES_FILE, META_FILE = "frames.csv", "boxes.csv", "meta.json"


def version_dir(output_dir: Path, version: str, input_root: Path, overwrite: bool) -> Path:
    """Return ``output_dir / version`` after the safety checks.

    Raises:
        ValueError: Bad version name, output inside ``input_root``, or the
            version exists and ``overwrite`` is False.
    """
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"invalid version {version!r}: use letters, digits, '.', '_' or '-'")
    target = (output_dir / version).resolve()
    if target.is_relative_to(input_root.resolve()):
        raise ValueError(f"output {target} is inside the input root {input_root.resolve()}; "
                         "never write into the raw dataset")
    if target.exists() and not overwrite:
        raise ValueError(f"version {target} already exists; pass --overwrite to replace it "
                         "or choose another --version")
    return target


def write_version(target: Path, frames: list[dict], frame_columns: list[str],
                  boxes: list[dict], box_columns: list[str], meta: dict) -> None:
    """Write the three files of one version (each one atomically).

    Raises:
        OSError: A file cannot be written.
    """
    write_rows_atomic(frames, target / FRAMES_FILE, frame_columns)
    write_rows_atomic(boxes, target / BOXES_FILE, box_columns)
    fd, tmp = tempfile.mkstemp(prefix=f".{META_FILE}.", suffix=".tmp", dir=target)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, target / META_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
