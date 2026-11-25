"""CLI: run the curation pipeline from raw videos to an exported dataset with one command.

Usage:
    python -m ml.data_cleaning.run --pipeline uclm [--raw-input DIR] [--from STAGE] \\
        [--to STAGE] [--dry-run] [--overwrite]

``--pipeline`` is a name under ``ml/data_cleaning/pipelines/`` or a path to a
.json file. ``--raw-input`` replaces the pipeline's ``raw_input`` (the folder
that holds the raw videos) for this run. Stages run in a fixed order (s00_register,
s00_split, s01_extract, s02_redundancy, s05a_preannotate, s05r_review (export),
s05_import_labels, s07_quality, s08_materialize, s10_export); ``--from``/``--to``
select an inclusive range. ``--overwrite`` reaches only the stages that accept
it (s01_extract, s05a_preannotate, s05r_review, s05_import_labels,
s08_materialize). ``--dry-run`` prints the equivalent ``python -m`` commands
and runs nothing.

ONP review: without the pipeline key ``onp_review`` (an ``s05r_review import``
version folder) the run pauses after ``s05r_review export`` (or before
``s05_import_labels`` when the range starts there): run status
``paused_for_review``, exit code 0, and the printed steps say how to review in
CVAT, import the review, set ``onp_review`` and rerun with
``--from s05_import_labels``. With ``onp_review`` s05a_preannotate and
s05r_review are skipped and s05_import_labels gets ``--reviewed-onp``.

Exit codes: 0 every selected stage ran or the run paused for the ONP review;
the failing stage's own code when one fails (the run stops there); 2 invalid
pipeline file or stage names.
"""

from __future__ import annotations

import argparse
import sys
from typing import Mapping

from .orchestrator import StageRunner, run_pipeline
from .pipeline import STAGES, load_pipeline, select_stages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ml.data_cleaning.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", required=True,
                        help="Pipeline name (pipelines/<name>.json) or path to a .json file.")
    parser.add_argument("--raw-input", default=None, metavar="DIR",
                        help="Folder with the raw videos; overrides the pipeline's raw_input.")
    parser.add_argument("--from", dest="start", default=None, metavar="STAGE",
                        help=f"First stage to run (default {STAGES[0]}).")
    parser.add_argument("--to", dest="end", default=None, metavar="STAGE",
                        help=f"Last stage to run (default {STAGES[-1]}).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the stage commands without running anything.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Forward --overwrite to the stages that support it.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None,
         runners: Mapping[str, StageRunner] | None = None) -> int:
    """Run the selected stages; ``runners`` (stage -> main) is injectable for tests."""
    args = parse_args(argv)
    try:
        config = load_pipeline(args.pipeline, raw_input=args.raw_input)
        stages = select_stages(args.start, args.end)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    result = run_pipeline(config, stages, overwrite=args.overwrite, dry_run=args.dry_run,
                          runners=runners)
    return result.exit_code
