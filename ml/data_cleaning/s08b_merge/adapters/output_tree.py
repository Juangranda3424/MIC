"""Adapter: the merged output folder (marker-guarded overwrite).

Same safety pattern as ``s08_materialize``: a non-empty output is replaced
only with ``--overwrite`` and only when its marker says this stage wrote it,
so neither a mistyped path nor a plain s08 output is ever wiped. The output
never lives inside an input (and never contains one).

The marker file is the s08 one (``.materialize_dataset``) because
``s10_export`` requires it; its text names this stage.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ...s08_materialize.adapters.output_tree import MARKER

STAGE = "ml.data_cleaning.s08b_merge"


def check_output(output: Path, inputs: list[Path], overwrite: bool) -> str | None:
    """Return why ``output`` cannot be written, or None when it is safe."""
    out = output.resolve()
    for source in inputs:
        src = source.resolve()
        if out.is_relative_to(src):
            return f"output {out} is inside the input {src}; refusing"
        if src.is_relative_to(out):
            return f"output {out} contains the input {src}; refusing"
    if out.exists() and not out.is_dir():
        return f"output is not a directory: {out}"
    if out.is_dir() and any(out.iterdir()):
        if not overwrite:
            return f"output {out} is not empty; pass --overwrite to replace it"
        marker = out / MARKER
        if not marker.is_file() or STAGE not in marker.read_text(encoding="utf-8"):
            return f"output {out} was not created by this stage (no {MARKER} from {STAGE}); refusing"
    return None


def prepare_output(output: Path, overwrite: bool) -> None:
    """Empty the output when overwriting (already checked safe) and mark it as ours."""
    if overwrite and output.is_dir():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).write_text(f"created by python -m {STAGE}\n", encoding="utf-8")
