"""CLI: recall of a pre-annotation detector per object and the SAM 3 fallback list (S4).

For every object the detector pre-annotates (``common/onp_objects.py``), takes
the first ``--sample-size`` reviewed frames holding a reviewed box of the
object (review order, frames the pre-annotation run read), matches the
reviewed boxes one-to-one with the detector proposals (IoU >= ``--iou``) and
reports recall = detected / instances. Decision: ``sam3_fallback`` when recall
is below ``--threshold``, ``ok`` when it reaches it, ``insufficient_sample``
when the object has fewer sample frames than ``--sample-size``.

Outputs ``recall.csv`` and ``meta.json`` in ``<output-dir>/<version>/``
(default ``ml/datasets/preannotations/recall/v1``). Prints one line per object
and, last, the objects to route to SAM 3 in the pre-annotation config, e.g.
``sam3 objects: ["escoba", "tripode"]`` or ``sam3 objects: none``.

Exit codes: 0 recall written; 2 invalid argument, missing file or column,
malformed row, image size mismatch between proposals and review, unsafe
version or output inside an input, or an existing version without
``--overwrite``. Nothing is written on exit 2.

Usage:
    python -m ml.data_cleaning.s06b_detector_recall \\
        --proposals ml/datasets/preannotations/v1 --reviewed ml/datasets/review/import/v1 \\
        [--detector yoloe] [--sample-size 50] [--threshold 0.5] [--iou 0.5] \\
        [--output-dir ml/datasets/preannotations/recall] [--version v1] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters.io import version_dir, write_version
from .application.measure import build_meta, read_inputs, summary_lines
from .domain.recall import RecallParams, measure_recall, validate_params

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/preannotations/recall"
DEFAULTS = RecallParams()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proposals", type=Path, required=True,
                        help="s05a_preannotate version folder (proposals.csv, frames.csv).")
    parser.add_argument("--reviewed", type=Path, required=True,
                        help="s05r_review import version folder (reviewed_boxes.csv, "
                             "review_status.csv).")
    parser.add_argument("--detector", default=DEFAULTS.detector,
                        help="Catalog detector to measure: coco or yoloe (default %(default)s).")
    parser.add_argument("--sample-size", type=int, default=DEFAULTS.sample_size,
                        help="Reviewed frames per object, >= 1 (default %(default)s).")
    parser.add_argument("--threshold", type=float, default=DEFAULTS.threshold,
                        help="Recall below which an object goes to SAM 3, in (0, 1] "
                             "(default %(default)s).")
    parser.add_argument("--iou", type=float, default=DEFAULTS.iou,
                        help="Minimum IoU for a proposal to detect an instance, in (0, 1] "
                             "(default %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Parent of the version folder "
                             "(default ml/datasets/preannotations/recall).")
    parser.add_argument("--version", default="v1",
                        help="Output version folder name (default %(default)s).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing version (never replaced without it).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the recall stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    params = RecallParams(args.detector, args.sample_size, args.threshold, args.iou)
    try:
        validate_params(params)
        target = version_dir(args.output_dir, args.version,
                             {"proposals": args.proposals, "reviewed": args.reviewed},
                             args.overwrite)
        result = measure_recall(read_inputs(args.proposals, args.reviewed), params)
    except (OSError, ValueError) as exc:  # RecallError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    write_version(target, result.rows,
                  build_meta(result, params, args.version, args.proposals, args.reviewed))
    for line in summary_lines(result, params):
        print(line)
    return 0
