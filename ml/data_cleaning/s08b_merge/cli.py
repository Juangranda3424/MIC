"""CLI: merge several s08_materialize datasets into one train / val / test tree (stage 8b).

Each ``--source NAME=PATH`` is a finished ``s08_materialize`` output (marker
``.materialize_dataset``, ``leakage_report.json`` without blocking failures,
``materialized_index.csv``). Each source keeps its own curation and split:
its frames go to the same split in the merged tree. The stage refuses (exit
1, nothing written) when an input is not mergeable, the inputs declare
different classes, a ``frame_id`` or output file name is in two inputs, or
the s08 leakage checks fail on the union (``video_id`` in one split,
identical files and every class in every split block; cross-split pHash
near-duplicates warn). Fingerprints come from the input indexes, so nothing
is re-hashed. Input warnings (e.g. UCLM subject/camera) are carried into
the merged status.

Output (``--output``, default ``ml/datasets/processed/<--name>``)::

    images/{train,val,test}/<frame_id>.jpg   hardlinks to the input files (copies with
    labels/{train,val,test}/<frame_id>.txt   --link copy or across filesystems)
    materialized_index.csv                   input rows plus a first ``dataset`` column
    leakage_report.json, .materialize_dataset (marker)

Inputs are never modified; hardlinks share the inode, never edit the output
in place. ``data.yaml``, the card and ``checksums.sha256`` come from
``s10_export``, as for any s08 output.

Exit codes: 0 merged (warnings allowed); 1 an input is not mergeable or a
blocking check failed (nothing written); 2 bad arguments, unreadable inputs,
invalid config or unsafe output path.

Usage:
    python -m ml.data_cleaning.s08b_merge --source uclm=ml/datasets/processed/uclm_v1 \\
        --source mock_attack=ml/datasets/mock_attack/processed/mock_attack_v1 \\
        [--name merged_v1] [--output ...] [--config ...] [--link hardlink|copy] \\
        [--overwrite] [--check-only]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ..s08_materialize.adapters.json_io import load_config, write_json_atomic
from ..s08_materialize.adapters.output_tree import LINK_MODES, MARKER, place_image
from .adapters.inputs import read_source
from .adapters.output_tree import check_output, prepare_output
from .application.merge import build_report, plan_merge, summary_lines, write_merge
from .domain.errors import MergeError
from .domain.merge import parse_source_spec

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED = PROJECT_ROOT / "ml/datasets/processed"
DEFAULT_CONFIG = (Path(__file__).resolve().parents[1]
                  / "s08_materialize/config/materialize_config.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", default=[], metavar="NAME=PATH",
                        help="An s08 output and its dataset name; repeat, at least twice.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="s08 materialize config (near-duplicate settings).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: ml/datasets/processed/<--name>.")
    parser.add_argument("--name", default="merged_v1")
    parser.add_argument("--link", choices=LINK_MODES, default="hardlink")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an output created by this stage (marker required).")
    parser.add_argument("--check-only", action="store_true",
                        help="Run the input and leakage checks; write no tree.")
    return parser.parse_args(argv)


def _sources(specs: list[str]) -> dict[str, Path]:
    """Return ``{name: path}``; raises MergeError on bad, repeated or too few sources."""
    if len(specs) < 2:
        raise MergeError("give at least two --source NAME=PATH")
    sources: dict[str, Path] = {}
    for spec in specs:
        name, path = parse_source_spec(spec)
        if name in sources:
            raise MergeError(f"--source name {name!r} given twice")
        if not Path(path).is_dir():
            raise MergeError(f"--source {name}: not a directory: {path}")
        sources[name] = Path(path)
    resolved = [p.resolve() for p in sources.values()]
    if len(set(resolved)) != len(resolved):
        raise MergeError("the same dataset folder is given twice")
    return sources


def main(argv: list[str] | None = None) -> int:
    """Run the merge stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    started = time.monotonic()
    output = args.output or DEFAULT_PROCESSED / args.name
    mode = "check-only" if args.check_only else "merge"
    try:
        inputs = _sources(args.source)
        config = load_config(args.config)
        if not args.check_only:
            unsafe = check_output(output, list(inputs.values()), args.overwrite)
            if unsafe:
                raise ValueError(unsafe)
        sources = [read_source(name, path) for name, path in inputs.items()]
        plan = plan_merge(sources, config, MARKER)
    except (OSError, ValueError) as exc:  # MergeError and JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if plan.errors:
        for line in plan.errors:
            print(f"ERROR: {line}", file=sys.stderr)
        print("ERROR: inputs not mergeable; nothing written", file=sys.stderr)
        return 1
    report = build_report(plan, mode, {"sources": {n: str(p) for n, p in inputs.items()},
                                       "config": str(args.config)})
    for line in summary_lines(plan, report):
        print(line)
    if plan.blocked:
        failed = [c.id for c in plan.checks if c.status == "fail"]
        print(f"ERROR: blocking: {', '.join(failed)}; nothing merged", file=sys.stderr)
        return 1
    if args.check_only:
        print("check-only: nothing written")
        return 0
    prepare_output(output, args.overwrite)
    methods = write_merge(plan, inputs, output, args.link, place_image)
    report["link"] = {"requested": args.link, "hardlink": methods["hardlink"],
                      "copy": methods["copy"]}
    report["output"] = str(output)
    report["runtime_s"] = round(time.monotonic() - started, 1)
    write_json_atomic(output / "leakage_report.json", report)
    print(f"merged {len(plan.rows)} frames in {output} (hardlink {methods['hardlink']}, "
          f"copy {methods['copy']}; {report['runtime_s']} s)")
    return 0
