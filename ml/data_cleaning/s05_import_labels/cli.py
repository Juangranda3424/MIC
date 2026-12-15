"""CLI: import existing per-frame labels (boxes) for the kept frames of frames_index.csv.

For every kept frame, the label file beside its video (profile ``labels``
block; UCLM: COCO ``label.json``) is looked up at image id
``source_frame + frame_id_offset``; with image-sequence input (``mock_attack``:
VOC, ``location: beside_image``) each frame reads the xml beside its image. Class names map to unified categories
through the profile category map; boxes are scaled to the frame size when the
profile says so (``coordinate_space``), clipped to the frame and dropped when
their area is below 1 px; a frame without its VOC xml is ``missing_in_labels``.

The reviewed non-dangerous object (ONP) labels of ``s05r_review import``
(``--reviewed-onp``) are the second source: a frame is background (``empty``,
or ``negative`` for a ``sin_objeto`` video) only when its ONP review is
confirmed. Without ``--reviewed-onp`` every frame is ``unlabeled`` (there is
no weapon-only mode); weapon videos without a label file stay ``unlabeled``.
Each box row records ``box_source`` (``native`` | ``onp_review``) and
``original_class``.

Excluded data (profile ``excluded_labels``, e.g. long firearms): every frame
of a video with an excluded raw label, and every frame with a box of one, is
``excluded`` with its ``exclusion_reason``; it gets no box and is never
background. The counts are in the summary and in ``meta.json``.

Outputs go to ``<output-dir>/<version>/``: ``frames.csv``, ``boxes.csv`` and
``meta.json``. An existing version is never replaced without ``--overwrite``;
nothing is written inside ``--input``.

Exit codes: 0 ok; 1 label errors (frames missing in their label file, box
classes that do not map to a category that takes boxes; the outputs are still
written and list them); 2 unreadable or invalid inputs (missing file or
column, invalid label file or profile, profile without labels, unsafe or
existing output version, unreadable or invalid ONP review).

Usage:
    python -m ml.data_cleaning.s05_import_labels --input <raw dataset root> \\
        [--profile uclm] [--manifest ml/datasets/interim/manifest.csv] \\
        [--index ml/datasets/interim/frames_index.csv] \\
        [--reviewed-onp ml/datasets/review/onp/<version>] \\
        [--output-dir ml/datasets/labels] [--version v1] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ..common.csv_io import read_rows
from ..common.profile import load_profile
from .adapters.coco_reader import read_coco
from .adapters.onp_review_reader import read_onp_review
from .adapters.output_store import version_dir, write_version
from .adapters.voc_reader import find_voc_files, read_voc
from .application.import_labels import (
    BOX_COLUMNS, FRAME_COLUMNS, INDEX_COLUMNS, MANIFEST_COLUMNS, build_meta, import_labels,
    summary_lines,
)
from .ports import LabelReader

READERS: dict[str, LabelReader] = {"coco": read_coco, "voc": read_voc}

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM = PROJECT_ROOT / "ml/datasets/interim"
DEFAULT_MANIFEST = INTERIM / "manifest.csv"
DEFAULT_INDEX = INTERIM / "frames_index.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ml/datasets/labels"
MAX_LISTED_ERRORS = 50


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True,
                        help="Raw dataset root (manifest rel_path is relative to it).")
    parser.add_argument("--profile", default="uclm",
                        help="Profile name in ml/data_cleaning/profiles or path to a .json.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--reviewed-onp", type=Path, default=None,
                        help="s05r_review import version folder (review_status.csv, "
                             "reviewed_boxes.csv). Without it every frame is unlabeled.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the files of an existing version.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, reader: LabelReader | None = None) -> int:
    """Run the import end to end; return the exit code (see module docstring).

    ``reader`` defaults to the reader of the profile's ``labels.format``.
    """
    args = parse_args(argv)
    started = time.monotonic()
    try:
        profile = load_profile(args.profile)
        target = version_dir(args.output_dir, args.version, args.input, args.overwrite)
        manifest = read_rows(args.manifest, MANIFEST_COLUMNS, "manifest")
        index = read_rows(args.index, INDEX_COLUMNS, "frames index")
        if profile.labels is not None and reader is None:
            reader = READERS[profile.labels.format]
        onp = None if args.reviewed_onp is None else read_onp_review(args.reviewed_onp)
        result = import_labels(index, manifest, args.input, profile, reader, find_voc_files,
                               onp)
    except (OSError, ValueError) as exc:  # ImportLabelsError and JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = build_meta(result, profile, args.version, created_at)
    write_version(target, result.frames, FRAME_COLUMNS, result.boxes, BOX_COLUMNS, meta)
    for message in result.errors[:MAX_LISTED_ERRORS]:
        print(f"ERROR: {message}", file=sys.stderr)
    if len(result.errors) > MAX_LISTED_ERRORS:
        print(f"ERROR: ... {len(result.errors) - MAX_LISTED_ERRORS} more", file=sys.stderr)
    for line in summary_lines(result):
        print(line)
    print(f"labels written to {target} ({time.monotonic() - started:.1f} s)")
    return 1 if result.errors else 0
