"""Adapter: read COCO documents from a CVAT COCO 1.0 export (``.zip``) or a bare ``.json``.

A CVAT task export holds ``annotations/instances_<subset>.json`` (``default``
when the task has no subsets); every such member is read, without extracting
anything to disk. Any other file is parsed as one JSON document.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from ..domain.errors import ReviewError

INSTANCES_MEMBER = re.compile(r"(?:^|/)annotations/instances_[^/]+\.json$")


def load_cvat_export(path: Path) -> list[dict]:
    """Return the COCO documents of one export, in member name order.

    Raises:
        OSError: The file cannot be read.
        ValueError: Invalid JSON.
        ReviewError: A zip without ``annotations/instances_*.json`` or a bad zip.
    """
    if not zipfile.is_zipfile(path):
        return [json.loads(path.read_text(encoding="utf-8"))]
    try:
        with zipfile.ZipFile(path) as archive:
            members = sorted(n for n in archive.namelist() if INSTANCES_MEMBER.search(n))
            if not members:
                raise ReviewError(f"{path}: no annotations/instances_*.json in the zip; "
                                  "export the task as COCO 1.0")
            return [json.loads(archive.read(name).decode("utf-8")) for name in members]
    except zipfile.BadZipFile as exc:
        raise ReviewError(f"{path}: unreadable zip ({exc})") from exc
