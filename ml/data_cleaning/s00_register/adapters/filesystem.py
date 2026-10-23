"""Adapter: read-only filesystem access (video and image discovery, hashing, labels).

The defaults reproduce the built-in layout; a dataset profile passes its own
extensions, generic file stem and label file name.
"""

from __future__ import annotations

import hashlib
import re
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


def find_frame_sets(root: Path, file_regex: str, extensions: Iterable[str]
                    ) -> tuple[dict[tuple[str, str], list[tuple[int, Path]]], list[Path]]:
    """Group the images under ``root`` into frame sets (image-sequence input).

    An image is a file whose lowercase extension is in ``extensions``; its
    stem must fully match ``file_regex`` (groups ``segment`` and ``frame``).

    Returns:
        ``(sets, unmatched)``: ``sets`` maps ``(folder relative to root as
        posix, segment)`` to its ``(frame number, path)`` pairs sorted by frame
        number; ``unmatched`` lists the images whose name does not match,
        sorted by path. Other files (e.g. annotation .xml) are ignored.
    """
    allowed = frozenset(extensions)
    pattern = re.compile(file_regex)
    sets: dict[tuple[str, str], list[tuple[int, Path]]] = {}
    unmatched: list[Path] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed):
        match = pattern.fullmatch(path.stem)
        if match is None:
            unmatched.append(path)
            continue
        key = (path.parent.relative_to(root).as_posix(), match["segment"])
        sets.setdefault(key, []).append((int(match["frame"]), path))
    for frames in sets.values():
        frames.sort(key=lambda item: (item[0], item[1]))
    return sets, unmatched


def sha256_set(paths: Iterable[Path]) -> str:
    """Return the hash of a set of files, independent of their names and order.

    sha256 over the sorted per-file hex sha256 digests, each followed by ``\\n``.
    """
    digests = sorted(sha256_file(path) for path in paths)
    return hashlib.sha256("".join(d + "\n" for d in digests).encode("ascii")).hexdigest()
