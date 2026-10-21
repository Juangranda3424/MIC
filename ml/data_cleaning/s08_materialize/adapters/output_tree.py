"""Adapter: the output folder (marker-guarded overwrite) and image placement.

Same safety pattern as ``s01_extract``: a non-empty output is replaced only
with ``--overwrite`` and only when it holds this stage's marker file, so a
mistyped path never wipes an unrelated folder. The output never lives inside
the frames dir (and never contains it).
"""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path

MARKER = ".materialize_dataset"
LINK_MODES = ("hardlink", "copy")
# Link errors meaning "this filesystem pair cannot hardlink": copy instead.
_CANNOT_LINK_HERE = {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP}


def check_output(output: Path, frames_dir: Path, overwrite: bool) -> str | None:
    """Return why ``output`` cannot be written, or None when it is safe."""
    out = output.resolve()
    frames = frames_dir.resolve()
    if out.is_relative_to(frames):
        return f"output {out} is inside the frames dir {frames}; refusing"
    if frames.is_relative_to(out):
        return f"output {out} contains the frames dir {frames}; refusing"
    if out.exists() and not out.is_dir():
        return f"output is not a directory: {out}"
    if out.is_dir() and any(out.iterdir()):
        if not overwrite:
            return f"output {out} is not empty; pass --overwrite to replace it"
        if not (out / MARKER).is_file():
            return f"output {out} was not created by this stage (no {MARKER}); refusing"
    return None


def prepare_output(output: Path, overwrite: bool) -> None:
    """Empty the output when overwriting (already checked safe) and mark it as ours."""
    if overwrite and output.is_dir():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).write_text("created by python -m ml.data_cleaning.s08_materialize\n",
                                 encoding="utf-8")


def place_image(src: Path, dst: Path, mode: str,
                link_fn: Callable[[Path, Path], None] = os.link) -> str:
    """Hardlink (``mode`` hardlink) or copy ``src`` to ``dst``; return the method used.

    A hardlink across filesystems (EXDEV) or on a filesystem without
    hardlinks falls back to a copy; other link errors propagate. Hardlinks share the inode: never edit an output image
    in place, it would change the frame too.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            link_fn(src, dst)
            return "hardlink"
        except OSError as exc:
            if exc.errno not in _CANNOT_LINK_HERE:
                raise
    shutil.copyfile(src, dst)
    return "copy"
