"""Adapter: read-only filesystem access (video discovery, hashing, labels)."""

from __future__ import annotations

import hashlib
from pathlib import Path

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
HASH_CHUNK = 1024 * 1024


def find_videos(root: Path) -> list[Path]:
    """Return every video file under ``root`` (by extension), sorted by path."""
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, read in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_id_for(path: Path) -> str:
    """Return the video id: folder name for ``<id>/video.ext`` layouts, else the file stem."""
    return path.parent.name if path.stem.lower() == "video" else path.stem


def has_label_json(path: Path) -> bool:
    """Return True when a ``label.json`` sits next to the video file."""
    return (path.parent / "label.json").is_file()
