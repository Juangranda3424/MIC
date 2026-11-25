"""File adapters: the versioned output folder (``recall.csv``, ``meta.json``).

A version is built in a hidden staging folder beside it and then moved into
place, so a failed run leaves no partial version. A version that already
exists is never replaced without ``overwrite``, and the output may not sit
inside an input folder.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from ...common.csv_io import write_rows_atomic
from ..domain.errors import RecallError
from ..domain.recall import RECALL_COLUMNS

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RECALL_FILE, META_FILE = "recall.csv", "meta.json"


def version_dir(output_dir: Path, version: str, protected: dict[str, Path],
                overwrite: bool) -> Path:
    """Return ``output_dir / version`` (resolved) after the safety checks.

    Args:
        protected: ``{name: input dir}``; the output may not sit inside any of them.

    Raises:
        RecallError: Bad version name, output inside an input dir, or the
            version exists and ``overwrite`` is False.
    """
    if not VERSION_PATTERN.fullmatch(version):
        raise RecallError(f"invalid version {version!r}: use letters, digits, '.', '_' or '-'")
    target = (output_dir / version).resolve()
    for name, path in protected.items():
        if target.is_relative_to(path.resolve()):
            raise RecallError(f"output {target} is inside the {name} dir {path.resolve()}; "
                              "choose another --output-dir")
    if target.exists() and not overwrite:
        raise RecallError(f"version {target} already exists; pass --overwrite to replace it "
                          "or choose another --version")
    return target


def write_version(target: Path, rows: list[dict], meta: dict) -> tuple[Path, Path]:
    """Write ``recall.csv`` and ``meta.json`` into ``target`` via a staging folder.

    On any error the staging folder is removed and ``target`` is untouched.

    Raises:
        OSError: A file cannot be written.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".staging", dir=target.parent))
    try:
        write_rows_atomic(rows, stage / RECALL_FILE, RECALL_COLUMNS)
        with (stage / META_FILE).open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.chmod(stage / META_FILE, 0o644)
        os.chmod(stage, 0o755)
        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return target / RECALL_FILE, target / META_FILE
