"""Adapter: sample video frames to JPEG with ffmpeg.

ffmpeg's ``select`` filter keeps every ``step``-th decoded frame (``n`` is the
0-indexed source frame number), so output k (1-based) is source frame
``(k - 1) * step``. Outputs are then renamed to ``<video_id>_f<source:05d>.jpg``
so every file name traces back to its video and frame.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..ports import ExtractedFrame, ExtractionFailed

_TMP_PREFIX = ".tmp_"


class FfmpegExtractor:
    """FrameExtractor backed by the ffmpeg binary."""

    def __init__(self, binary: str = "ffmpeg", timeout_s: float = 600.0):
        self.binary = binary
        self.timeout_s = timeout_s

    def __call__(self, video: Path, out_dir: Path, video_id: str, step: int,
                 jpeg_quality: int) -> list[ExtractedFrame]:
        """Write every ``step``-th frame of ``video`` into ``out_dir``.

        Raises:
            ExtractionFailed: ffmpeg is missing, fails, times out or writes nothing.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        _remove_temp(out_dir)
        command = [
            self.binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video),
            "-vf", f"select='not(mod(n\\,{step}))'", "-fps_mode", "vfr",
            "-q:v", str(jpeg_quality), str(out_dir / f"{_TMP_PREFIX}%06d.jpg"),
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True,
                                  timeout=self.timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            _remove_temp(out_dir)
            raise ExtractionFailed(f"ffmpeg could not run: {exc}") from exc
        if done.returncode != 0:
            _remove_temp(out_dir)
            tail = " | ".join(done.stderr.strip().splitlines()[-3:])
            raise ExtractionFailed(f"ffmpeg exit {done.returncode}: {tail}")
        outputs = sorted(out_dir.glob(f"{_TMP_PREFIX}*.jpg"))
        if not outputs:
            raise ExtractionFailed("ffmpeg wrote no frames")
        records = []
        for index, tmp in enumerate(outputs):
            source_frame = index * step
            final = out_dir / f"{video_id}_f{source_frame:05d}.jpg"
            tmp.replace(final)
            records.append(ExtractedFrame(source_frame, final))
        return records


def _remove_temp(out_dir: Path) -> None:
    """Delete leftover temporary outputs of an earlier or failed run."""
    for tmp in out_dir.glob(f"{_TMP_PREFIX}*.jpg"):
        tmp.unlink()
