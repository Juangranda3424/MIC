"""Shared fakes and fixtures for the register-stage tests (no real ffprobe)."""

from __future__ import annotations

import json
from pathlib import Path


def fake_probe(path: Path, timeout: int = 30) -> dict:
    """Probe stub returning a valid 640x480 @ 30 fps h264 video."""
    return {"fps": 30.0, "width": 640, "height": 480, "duration_s": 2.5, "codec": "h264"}


def failing_probe(path: Path, timeout: int = 30) -> dict | None:
    """Probe stub simulating an unreadable video."""
    return None


def probe_with(**overrides):
    """Return a probe stub like ``fake_probe`` with some fields overridden."""
    def _probe(path: Path, timeout: int = 30) -> dict:
        return {**fake_probe(path), **overrides}

    return _probe


def make_video(root: Path, category: str, vid: str, data: bytes, license_name=None) -> None:
    """Create ``<root>/<category>/<vid>/video.mp4`` and optionally a label.json."""
    folder = root / category / vid
    folder.mkdir(parents=True)
    (folder / "video.mp4").write_bytes(data)
    if license_name is not None:
        (folder / "label.json").write_text(
            json.dumps({"licenses": [{"name": license_name}], "images": [{"width": 1, "height": 1}]})
        )
