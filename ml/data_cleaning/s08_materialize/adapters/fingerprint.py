"""Adapter: sha256 of the image bytes and its 64-bit pHash.

The pHash reuses stage 2: the same Pillow 32x32 LANCZOS gray input
(``s02_redundancy.adapters.image_features``) and the same DCT hash
(``s02_redundancy.domain.phash``), so distances mean the same in both stages.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ...s02_redundancy.adapters.image_features import load_features
from ...s02_redundancy.domain.phash import phash

_THUMB = 8  # the MSE thumbnail is not used here: smallest allowed size


def fingerprint(path: Path) -> tuple[str, int]:
    """Return ``(sha256 hex, pHash)`` of one frame.

    Raises:
        OSError: Missing, unreadable or undecodable image.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    small, _ = load_features(path, _THUMB)
    return digest, phash(small)
