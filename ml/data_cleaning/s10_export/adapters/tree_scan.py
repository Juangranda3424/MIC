"""Adapter: list a dataset's ``images/<split>`` and ``labels/<split>`` and check image headers.

Images are opened with Pillow only to read the header (format and size): no
full decode, so a 7k-frame dataset scans in seconds. Hidden files are ignored.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ..domain.data_yaml import SPLITS
from ..domain.validation import SplitListing


def image_header_error(path: Path) -> str | None:
    """Return why ``path`` is not a readable image, or None when its header is valid."""
    try:
        with Image.open(path) as image:
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return str(exc) or type(exc).__name__
    if width <= 0 or height <= 0:
        return f"invalid size {width}x{height}"
    return None


def _files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


def scan_split(dataset: Path, split: str) -> SplitListing:
    """Return what ``images/<split>`` and ``labels/<split>`` hold (labels read as UTF-8)."""
    images: dict[str, str] = {}
    unreadable: dict[str, str] = {}
    for path in _files(dataset / "images" / split):
        rel = path.relative_to(dataset).as_posix()
        images[path.stem] = rel
        error = image_header_error(path)
        if error is not None:
            unreadable[rel] = error
    labels: dict[str, tuple[str, str]] = {}
    for path in _files(dataset / "labels" / split):
        rel = path.relative_to(dataset).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            text = f"<unreadable: {exc}>"
        labels[path.stem] = (rel, text)
    return SplitListing(images=images, labels=labels, unreadable=unreadable)


def scan_tree(dataset: Path) -> dict[str, SplitListing]:
    """Scan train, val and test."""
    return {split: scan_split(dataset, split) for split in SPLITS}
