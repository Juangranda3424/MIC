"""Adapter: "extract" a segment of an image-sequence dataset by copying its images.

The second ``FrameExtractor`` implementation, used when the dataset profile
has ``input_kind: frames``. The "video" is the folder that holds the images
of the segment (manifest ``rel_path``); the images of segment ``video_id``
are those whose stem fully matches ``frames.file_regex`` with that
``segment``. Each image is copied (never linked, so later writes can not
reach the raw data) to ``<video_id>_f<N:05d><ext>``, where ``N`` is the frame
number from its name; that is the ``source_frame``. No re-encoding:
``jpeg_quality`` does not apply.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from ...common.profile import FramesSpec
from ..ports import ExtractedFrame, ExtractionFailed


class ImageSequenceExtractor:
    """FrameExtractor that copies the images of one segment (no ffmpeg)."""

    source_is_dir = True  # the manifest rel_path names a folder, not a file

    def __init__(self, spec: FramesSpec):
        self.pattern = re.compile(spec.file_regex)
        self.extensions = frozenset(spec.image_extensions)

    def __call__(self, video: Path, out_dir: Path, video_id: str, step: int,
                 jpeg_quality: int) -> list[ExtractedFrame]:
        """Copy every ``step``-th available image of segment ``video_id`` into ``out_dir``.

        The step counts the images present, in frame-number order, so gaps in
        the numbering are skipped and the first image is always kept.

        Raises:
            ExtractionFailed: The folder cannot be read, holds no image of the
                segment or an image cannot be copied.
        """
        try:
            images = self._segment_images(video, video_id)
        except OSError as exc:
            raise ExtractionFailed(f"cannot list images: {exc}") from exc
        if not images:
            raise ExtractionFailed(f"no images of segment {video_id!r} in {video}")
        records = []
        out_dir.mkdir(parents=True, exist_ok=True)
        for number, path in images[::step]:
            final = out_dir / f"{video_id}_f{number:05d}{path.suffix.lower()}"
            try:
                shutil.copyfile(path, final)
            except OSError as exc:
                raise ExtractionFailed(f"cannot copy {path.name}: {exc}") from exc
            records.append(ExtractedFrame(number, final))
        return records

    def _segment_images(self, folder: Path, video_id: str) -> list[tuple[int, Path]]:
        """Return ``(frame number, path)`` of the segment's images, sorted by number."""
        images = []
        for path in folder.iterdir():
            if not path.is_file() or path.suffix.lower() not in self.extensions:
                continue
            match = self.pattern.fullmatch(path.stem)
            if match is not None and match["segment"] == video_id:
                images.append((int(match["frame"]), path))
        return sorted(images)
