"""CLI: propose ``objeto_no_peligroso`` boxes on the kept frames for human review.

Runs the configured detectors (YOLO COCO and YOLOE, ``common/onp_objects.py``)
on every kept frame of frames_index.csv (with ``--redundancy``, only rows with
``selected=true``). The optional ``sam3`` detector (PROC-01 fallback) is
configured as ``"sam3": {"weights": "<path>/sam3.pt", "objects": ["escoba", ...]}``:
those YOLOE objects (low YOLOE recall) are prompted to SAM 3 with the same text
query instead of YOLOE, and their proposals carry ``detector=sam3``. ``sam3.pt``
is not downloaded automatically; obtain it by hand. Each detection is remapped to ``objeto_no_peligroso`` with
its object as subtype, filtered by ``confidence`` and clipped to the frame.
The outputs are proposals for human review: no later stage reads them yet.

Outputs go to ``<output-dir>/<version>/``: ``proposals.csv``, ``frames.csv``,
``proposals_coco.json`` and ``meta.json``. An existing version is never
replaced without ``--overwrite``; nothing is written inside ``--frames-dir``.
With ``--profile``, ``--input`` and ``--manifest`` (all three, or none) the hand-labelled
boxes of non-dangerous objects of the dataset (profile ``onp_native_labels``, raw class →
object) are read from the raw label files of the selected frames and added as proposals
with ``detector=native``, confidence 1.0, the raw class as ``query``, so they appear drawn
in the CVAT review; ``s05_import_labels`` skips those classes (they arrive only through the
reviewed ONP labels). The frames index then also needs ``source_frame``. Without those
options nothing changes.

Models are loaded only after the config, the inputs and the output target
pass their checks. ``ultralytics`` is needed only here
(``.venv/bin/pip install ultralytics``).

Exit codes: 0 ok; 1 unreadable frames (the outputs are still written and list
them); 2 invalid inputs or config, detector setup or detection errors
(e.g. ``ultralytics`` missing), unsafe or existing output version (nothing
written).

Usage:
    python -m ml.data_cleaning.s05a_preannotate \\
        [--index ml/datasets/interim/frames_index.csv] \\
        [--frames-dir ml/datasets/interim/frames] \\
        [--redundancy ml/datasets/interim/redundancy_index.csv] \\
        [--config ml/data_cleaning/s05a_preannotate/config/preannotate_config.json] \\
        [--output-dir ml/datasets/preannotations] [--version v1] [--overwrite] [--limit N] \\
        [--profile sohas --input <raw dataset root> --manifest ml/datasets/interim/manifest.csv]
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ..common.csv_io import read_rows
from ..common.profile import DatasetProfile, load_profile
from ..s05_import_labels.adapters.coco_reader import read_coco
from ..s05_import_labels.adapters.voc_reader import find_voc_files, read_voc
from ..s05_import_labels.application.import_labels import MANIFEST_COLUMNS
from ..s05_import_labels.application.native_onp import NativeOnp, native_onp_boxes
from .adapters.json_config import load_config
from .adapters.output_store import version_dir, write_version
from .adapters.ultralytics_detectors import build_detectors
from .application.preannotate import (
    FRAME_COLUMNS, INDEX_COLUMNS, PROPOSAL_COLUMNS, REDUNDANCY_COLUMNS, build_meta,
    check_inputs, coco_document, preannotate, selected_frames, summary_lines,
)
from .domain.errors import PreannotateError
from .ports import DetectorFactory

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM = PROJECT_ROOT / "ml/datasets/interim"
DEFAULT_INDEX = INTERIM / "frames_index.csv"
DEFAULT_FRAMES_DIR = INTERIM / "frames"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ml/datasets/preannotations"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/preannotate_config.json"
MAX_LISTED_ERRORS = 50
NATIVE_INDEX_COLUMNS = [*INDEX_COLUMNS, "source_frame"]
READERS = {"coco": read_coco, "voc": read_voc}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--redundancy", type=Path, default=None,
                        help="redundancy_index.csv: only frames with selected=true "
                             "(default: every kept frame).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the files of an existing version.")
    parser.add_argument("--limit", type=_positive_int, default=None,
                        help="Process only the first N selected frames (trial runs).")
    parser.add_argument("--profile", default=None,
                        help="Dataset profile (name or .json) whose onp_native_labels are "
                             "proposed as native boxes; needs --input and --manifest.")
    parser.add_argument("--input", type=Path, default=None,
                        help="Raw dataset root of the native label files (read only).")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="manifest.csv of the dataset (video_id, rel_path, source_category).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None,
         detector_factory: DetectorFactory = build_detectors) -> int:
    """Run the pre-annotation end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    started = time.monotonic()
    try:
        config = load_config(args.config)
        native_requested = _native_requested(args)
        index = read_rows(args.index, NATIVE_INDEX_COLUMNS if native_requested else INDEX_COLUMNS,
                          "frames index")
        redundancy = (read_rows(args.redundancy, REDUNDANCY_COLUMNS, "redundancy index")
                      if args.redundancy else None)
        check_inputs(index, redundancy, args.limit)
        profile, native = None, None
        if native_requested:
            profile = _native_profile(args.profile)
            native = _read_native(args, profile, selected_frames(index, redundancy, args.limit))
        target = version_dir(args.output_dir, args.version, args.frames_dir, args.overwrite)
        detectors = detector_factory(config)
        result = preannotate(index, args.frames_dir, detectors, config, redundancy,
                             args.limit, on_frame=_progress, native=native)
    except (OSError, ValueError, PreannotateError) as exc:  # JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inputs = {"index": str(args.index.resolve()), "frames_dir": str(args.frames_dir.resolve()),
              "redundancy": str(args.redundancy.resolve()) if args.redundancy else None,
              "limit": args.limit}
    if native is not None:
        inputs["native"] = {"profile": profile.name, "input": str(args.input.resolve()),
                            "manifest": str(args.manifest.resolve())}
    meta = build_meta(result, config, args.version, created_at, inputs,
                      profile.onp_native_labels if native is not None else None)
    write_version(target, result.proposals, PROPOSAL_COLUMNS, result.frames, FRAME_COLUMNS,
                  coco_document(result), meta)
    for message in result.failures[:MAX_LISTED_ERRORS]:
        print(f"ERROR: unreadable frame {message}", file=sys.stderr)
    if len(result.failures) > MAX_LISTED_ERRORS:
        print(f"ERROR: ... {len(result.failures) - MAX_LISTED_ERRORS} more", file=sys.stderr)
    for line in summary_lines(result, config):
        print(line)
    print(f"pre-annotations written to {target} ({time.monotonic() - started:.1f} s)")
    return 1 if result.failures else 0


def _native_requested(args: argparse.Namespace) -> bool:
    """True when the native options are given; all three or none.

    Raises:
        ValueError: Only some of ``--profile``, ``--input`` and ``--manifest`` are given.
    """
    given = [value is not None for value in (args.profile, args.input, args.manifest)]
    if any(given) and not all(given):
        raise ValueError("native proposals need --profile, --input and --manifest together")
    return all(given)


def _native_profile(name: str) -> DatasetProfile:
    """Load the profile and require its native ONP labels and a labels block.

    Raises:
        ValueError: The profile is invalid, has no ``onp_native_labels`` or no labels.
    """
    profile = load_profile(name)
    if not profile.onp_native_labels or profile.labels is None:
        raise ValueError(f"profile {profile.name!r} has no onp_native_labels "
                         "(nothing to preload as native proposals)")
    return profile


def _read_native(args: argparse.Namespace, profile: DatasetProfile,
                 frames: list[dict]) -> NativeOnp:
    """Read the native ONP boxes of the selected frames (same resolution as s05_import_labels)."""
    manifest = read_rows(args.manifest, MANIFEST_COLUMNS, "manifest")
    return native_onp_boxes(frames, manifest, args.input, profile,
                            READERS[profile.labels.format], find_voc_files)


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _progress(number: int, total: int, frame_id: str) -> None:
    """Print one progress line every 100 frames (and the last) to stderr."""
    if number % 100 == 0 or number == total:
        print(f"[{number}/{total}] {frame_id}", file=sys.stderr, flush=True)
