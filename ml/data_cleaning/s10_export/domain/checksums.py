"""``checksums.sha256``: one ``<sha256>  <relative path>`` line per file, sorted.

Same text format as GNU ``sha256sum`` (two spaces, text mode), so
``sha256sum -c checksums.sha256`` run from the dataset folder verifies it.
Paths that ``sha256sum`` would escape (backslash, newline) or that leave the
folder are refused rather than written wrongly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import PurePosixPath

_DIGEST = re.compile(r"[0-9a-f]{64}")


def _check_path(rel: str) -> None:
    if not rel or "\\" in rel or "\n" in rel or "\r" in rel:
        raise ValueError(f"checksum path {rel!r} cannot be written for sha256sum")
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"checksum path {rel!r} must be relative inside the dataset")


def render_checksums(digests: Mapping[str, str]) -> str:
    """Return the checksum file text for ``{relative posix path: sha256 hex}``, sorted by path.

    Raises:
        ValueError: a digest is not 64 lowercase hex characters, or a path is unsafe.
    """
    lines = []
    for rel in sorted(digests):
        digest = digests[rel]
        _check_path(rel)
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ValueError(f"{rel}: invalid sha256 {digest!r}")
        lines.append(f"{digest}  {rel}\n")
    return "".join(lines)
