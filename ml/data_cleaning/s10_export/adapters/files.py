"""Adapter: file hashing, JSON reading and atomic text writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_files(root: Path, rel_paths: Iterable[str],
                 progress: Callable[[int, int], None] | None = None) -> dict[str, str]:
    """Return ``{relative path: sha256}`` for files under ``root``."""
    rels = sorted(rel_paths)
    digests = {}
    for number, rel in enumerate(rels, start=1):
        digests[rel] = sha256_file(root / rel)
        if progress is not None:
            progress(number, len(rels))
    return digests


def load_json(path: Path):
    """Parse a JSON file (raises OSError or json.JSONDecodeError, a ValueError)."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically (temp file in the same dir, then ``os.replace``), mode 0644."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
