"""Adapter: ``FrameSetProbe`` implementation backed by Pillow (image-sequence input).

Only image headers are read (no full decode), so registering thousands of
images stays fast. The frame rate is not in the images: it is the fps the
profile declares for the sequence.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ..ports import ProbeResult


def probe_images(paths: Sequence[Path], fps: float) -> ProbeResult | None:
    """Describe a frame set as if it were one video.

    Args:
        paths: The images of one segment, in frame order.
        fps: Declared frame rate of the sequence (from the profile).

    Returns:
        ``fps`` as declared, ``width``/``height`` of the first image,
        ``duration_s = len(paths) / fps`` and ``codec`` the lowercase image
        format (e.g. ``"jpeg"``); None when the set is empty or any image
        cannot be identified. Images with another size than the first are
        reported on stderr (the first image's size is kept).
    """
    if not paths:
        return None
    sizes = []
    try:
        for path in paths:
            with Image.open(path) as image:
                sizes.append(image.size)
                if len(sizes) == 1:
                    codec = (image.format or "").lower()
    except (OSError, UnidentifiedImageError):
        return None
    width, height = sizes[0]
    odd = sum(1 for size in sizes if size != sizes[0])
    if odd:
        print(f"WARNING: {odd} image(s) differ from {width}x{height} in the set of "
              f"{paths[0].name}", file=sys.stderr)
    return {"fps": fps, "width": width, "height": height, "duration_s": len(paths) / fps,
            "codec": codec}
