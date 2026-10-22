"""Adapter: read-only filesystem access (video discovery, hashing, labels).

The defaults reproduce the built-in layout; a dataset profile passes its own
extensions, generic file stem and label file name.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
GENERIC_FILE_STEM = "video"
LABEL_FILE_NAME = "label.json"
HASH_CHUNK = 1024 * 1024


def find_videos(root: Path, extensions: Iterable[str] = VIDEO_EXTENSIONS) -> list[Path]:
    """Return every video file under ``root`` (by lowercase extension), sorted by path."""
    allowed = frozenset(extensions)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, read in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_id_for(path: Path, generic_file_stem: str = GENERIC_FILE_STEM) -> str:
    """Return the video id: folder name when the stem is generic (``<id>/video.ext``), else the stem.

    The stem comparison ignores case.
    """
    return path.parent.name if path.stem.lower() == generic_file_stem.lower() else path.stem


def has_label_json(path: Path, file_name: str = LABEL_FILE_NAME) -> bool:
    """Return True when the label file ``file_name`` sits next to the video file."""
    return (path.parent / file_name).is_file()
