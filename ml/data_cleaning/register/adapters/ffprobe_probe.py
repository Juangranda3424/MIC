"""Adapter: ``VideoProbe`` implementation backed by the ffprobe CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..ports import ProbeResult

FFPROBE_TIMEOUT = 30


def parse_fps(value: str | None) -> float | None:
    """Parse an ffprobe frame rate.

    Args:
        value: Rate such as ``"30000/1001"`` or ``"25"``.

    Returns:
        Frames per second, or None when blank, invalid or divided by zero.
    """
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            if float(den) == 0:
                return None
            return float(num) / float(den)
        return float(value)
    except ValueError:
        return None


def probe_video(path: Path, timeout: int = FFPROBE_TIMEOUT) -> ProbeResult | None:
    """Run ffprobe on the first video stream of a file.

    Args:
        path: Video file to inspect.
        timeout: Seconds before ffprobe is abandoned.

    Returns:
        fps/width/height/duration_s/codec, or None when ffprobe fails,
        times out or finds no video stream.
    """
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout)
        stream = (data.get("streams") or [None])[0]
        if not stream:
            return None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    duration = stream.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration_s = float(duration) if duration is not None else None
    except ValueError:
        duration_s = None
    return {
        "fps": parse_fps(stream.get("r_frame_rate")),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration_s": duration_s,
        "codec": stream.get("codec_name"),
    }
