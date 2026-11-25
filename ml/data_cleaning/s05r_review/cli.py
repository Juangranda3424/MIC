"""CLI: exchange ``objeto_no_peligroso`` proposals with CVAT for the mandatory human review (S5).

``export`` splits one s05a proposal version into CVAT review batches (one CVAT
task each, whole videos kept together when they fit): per batch
``batch_NNN/images/<frame_id>.jpg`` and ``batch_NNN/annotations/instances_default.json``
(COCO 1.0), plus ``labels.json``, ``batches.csv``, ``meta.json`` and
``HOW_TO_REVIEW.md`` at the version root. Nothing is written inside ``--frames-dir``.

``import`` reads the CVAT COCO 1.0 exports of reviewed batches (``.zip`` or
``.json``, one batch each, each batch once) and writes ``reviewed_boxes.csv``,
``review_status.csv`` (every frame of ``batches.csv``; frames of batches not
imported are ``reviewed=false``) and ``meta.json``. A frame counts as reviewed
when its batch is imported: export a CVAT task only after its job is complete.

Outputs go to ``<output-dir>/<version>/``; an existing version is never
replaced without ``--overwrite``. Stdlib only (no ultralytics / torch).

Exit codes: 0 ok; 2 invalid inputs (missing file, column or frame image,
malformed or unknown label, image outside the batches, export covering more
or less than one batch, batch imported twice, non-positive box), unsafe or
existing output version (nothing written).

Usage:
    python -m ml.data_cleaning.s05r_review export --proposals <s05a version dir> \\
        [--frames-dir ml/datasets/interim/frames] [--output-dir ml/datasets/review/cvat] \\
        [--version v1] [--overwrite] [--batch-size 500]
    python -m ml.data_cleaning.s05r_review import --batches <export version dir> \\
        --cvat-export task.zip [--cvat-export ...] [--output-dir ml/datasets/review/onp] \\
        [--version v1] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..common.csv_io import read_rows
from .adapters.cvat_files import load_cvat_export
from .adapters.output_store import (
    BATCHES_FILE, META_FILE, version_dir, write_export, write_import,
)
from .application import export_batches, import_reviews
from .domain.errors import ReviewError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "ml/datasets/interim/frames"
DEFAULT_CVAT_DIR = PROJECT_ROOT / "ml/datasets/review/cvat"
DEFAULT_REVIEWED_DIR = PROJECT_ROOT / "ml/datasets/review/onp"
DEFAULT_BATCH_SIZE = 500
COCO_FILE, FRAMES_FILE = "proposals_coco.json", "frames.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="proposals -> CVAT review batches")
    export.add_argument("--proposals", type=Path, required=True,
                        help="One s05a version folder (proposals_coco.json, frames.csv, meta.json).")
    export.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    export.add_argument("--output-dir", type=Path, default=DEFAULT_CVAT_DIR)
    export.add_argument("--batch-size", type=_positive_int, default=DEFAULT_BATCH_SIZE)
    imp = commands.add_parser("import", help="CVAT exports -> reviewed boxes and status")
    imp.add_argument("--batches", type=Path, required=True,
                     help="One export version folder (batches.csv).")
    imp.add_argument("--cvat-export", type=Path, action="append", required=True,
                     help="CVAT COCO 1.0 export (.zip or .json) of one batch; repeat per batch.")
    imp.add_argument("--output-dir", type=Path, default=DEFAULT_REVIEWED_DIR)
    for sub in (export, imp):
        sub.add_argument("--version", default="v1")
        sub.add_argument("--overwrite", action="store_true",
                         help="Replace an existing version.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand; return the exit code (see module docstring)."""
    args = parse_args(argv)
    run = _export if args.command == "export" else _import
    try:
        lines, target = run(args)
    except (OSError, ValueError, ReviewError) as exc:  # JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    print(f"{args.command} written to {target}")
    return 0


def _export(args: argparse.Namespace) -> tuple[list[str], Path]:
    """Plan, check and write one export version; return the summary and the folder."""
    target = version_dir(args.output_dir, args.version, args.frames_dir, "frames dir",
                         args.overwrite)
    source_meta = args.proposals / META_FILE
    source = json.loads(source_meta.read_text(encoding="utf-8"))
    coco = json.loads((args.proposals / COCO_FILE).read_text(encoding="utf-8"))
    frame_rows = read_rows(args.proposals / FRAMES_FILE, export_batches.FRAME_COLUMNS,
                           FRAMES_FILE)
    batches = export_batches.plan_export(coco, frame_rows, args.frames_dir, args.batch_size)
    meta = export_batches.build_export_meta(
        batches, args.batch_size, args.version, _now(),
        {"proposals": str(args.proposals.resolve()), "meta": str(source_meta.resolve()),
         "version": source.get("version") if isinstance(source, dict) else None},
        args.frames_dir)
    write_export(target,
                 [(b.batch_id, [(f.source, f.image_name) for f in b.frames],
                   export_batches.cvat_coco_document(b)) for b in batches],
                 export_batches.labels_document(), export_batches.batch_rows(batches),
                 export_batches.BATCH_COLUMNS, meta, export_batches.review_instructions(batches))
    return export_batches.summary_lines(batches, args.batch_size), target


def _import(args: argparse.Namespace) -> tuple[list[str], Path]:
    """Check and write one import version; return the summary and the folder."""
    target = version_dir(args.output_dir, args.version, args.batches, "batches dir",
                         args.overwrite)
    rows = read_rows(args.batches / BATCHES_FILE, import_reviews.BATCH_COLUMNS, BATCHES_FILE)
    exports = [import_reviews.CvatExport(str(path), load_cvat_export(path))
               for path in args.cvat_export]
    result = import_reviews.import_reviews(rows, exports)
    inputs = {"batches": str(args.batches.resolve()),
              "batches_meta": str((args.batches / META_FILE).resolve()),
              "cvat_exports": [str(path.resolve()) for path in args.cvat_export]}
    meta = import_reviews.build_import_meta(result, args.version, _now(), inputs)
    write_import(target, result.boxes, import_reviews.BOX_COLUMNS, result.status,
                 import_reviews.STATUS_COLUMNS, meta)
    return import_reviews.summary_lines(result), target


def _now() -> str:
    """UTC timestamp, ISO 8601 with ``Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value
