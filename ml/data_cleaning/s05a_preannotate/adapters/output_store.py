"""Adapter: the versioned output folder ``<output-dir>/<version>/``.

Files: ``proposals.csv``, ``frames.csv``, ``proposals_coco.json`` and
``meta.json``. A version that already exists is never replaced without
``overwrite``, and the output may not sit inside the frames dir.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from ...common.csv_io import write_rows_atomic

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
PROPOSALS_FILE, FRAMES_FILE = "proposals.csv", "frames.csv"
COCO_FILE, META_FILE = "proposals_coco.json", "meta.json"


def version_dir(output_dir: Path, version: str, frames_dir: Path, overwrite: bool) -> Path:
    """Return ``output_dir / version`` after the safety checks.

    Raises:
        ValueError: Bad version name, output inside ``frames_dir``, or the
            version exists and ``overwrite`` is False.
    """
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"invalid version {version!r}: use letters, digits, '.', '_' or '-'")
    target = (output_dir / version).resolve()
    if target.is_relative_to(frames_dir.resolve()):
        raise ValueError(f"output {target} is inside the frames dir {frames_dir.resolve()}; "
                         "never write into the extracted frames")
    if target.exists() and not overwrite:
        raise ValueError(f"version {target} already exists; pass --overwrite to replace it "
                         "or choose another --version")
    return target


def write_version(target: Path, proposals: list[dict], proposal_columns: list[str],
                  frames: list[dict], frame_columns: list[str], coco: dict, meta: dict) -> None:
    """Write the four files of one version (each one atomically).

    Raises:
        OSError: A file cannot be written.
    """
    write_rows_atomic(proposals, target / PROPOSALS_FILE, proposal_columns)
    write_rows_atomic(frames, target / FRAMES_FILE, frame_columns)
    _write_json_atomic(coco, target / COCO_FILE)
    _write_json_atomic(meta, target / META_FILE)


def _write_json_atomic(data: dict, path: Path) -> None:
    """Write ``data`` as indented JSON: a temp file in the same dir, then ``os.replace`` (0644)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
