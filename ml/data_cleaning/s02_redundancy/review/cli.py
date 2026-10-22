"""CLI: measure over-pruning by judging redundant pairs by hand.

Workflow:
  1. ``sample``: draw 30 redundant frames (seed 42) from redundancy_index.csv,
     only from ``--splits`` (default train,val: the test set never tunes
     anything). Each pair is the frame and its representative. Writes
     redundancy_review.csv with an empty ``judgment`` column. A review with any
     judgment filled is never replaced unless ``--overwrite``.
  2. ``serve``: judge every pair in the browser. A local server (127.0.0.1
     only) shows the redundant frame and its representative side by side;
     keys 1 ``same``, 2 ``different``, 0 clear. Each judgment is saved to the
     CSV right away. Ctrl+C stops it; re-run to resume.
  3. ``report``: the over-pruning rate, the share of judged pairs that are
     ``different`` (the drop would lose information).

Exit codes: 0 ok, 1 a review rule broke (invalid judgments, no redundant frame
to sample, size < 1), 2 unreadable or invalid inputs (unknown split, port in
use) or a refused overwrite.

Usage:
    python -m ml.data_cleaning.s02_redundancy.review sample [--size 30] [--seed 42] \\
        [--index ml/datasets/interim/redundancy_index.csv] \\
        [--output ml/datasets/interim/redundancy_review.csv] [--splits train,val] [--overwrite]
    python -m ml.data_cleaning.s02_redundancy.review serve \\
        [--review ml/datasets/interim/redundancy_review.csv] \\
        [--frames-index ml/datasets/interim/frames_index.csv] \\
        [--frames-dir ml/datasets/interim/frames] [--port 8765] [--no-browser]
    python -m ml.data_cleaning.s02_redundancy.review report \\
        [--review ml/datasets/interim/redundancy_review.csv]
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from collections import Counter
from pathlib import Path

from ...common.csv_io import read_rows, read_table, write_rows_atomic
from ...common.splits import TUNING_SPLITS, parse_splits
from ..adapters.review_server import PairReviewStore, make_server, read_review
from ..application.find_redundancy import OUTPUT_COLUMNS
from ..application.review import report_lines
from ..cli import DEFAULT_FRAMES_DIR, DEFAULT_OUTPUT, INTERIM
from ..cli import DEFAULT_INDEX as DEFAULT_FRAMES_INDEX
from ..domain.errors import RedundancyError
from ..domain.review import REVIEW_COLUMNS, review_report, sample_pairs

DEFAULT_REVIEW = INTERIM / "redundancy_review.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Draw the redundant pairs to judge.")
    sample.add_argument("--index", type=Path, default=DEFAULT_OUTPUT,
                        help="redundancy_index.csv written by the stage.")
    sample.add_argument("--output", type=Path, default=DEFAULT_REVIEW)
    sample.add_argument("--size", type=int, default=30)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--splits", default=",".join(TUNING_SPLITS),
                        help="Comma list of splits to sample from (default: train,val).")
    sample.add_argument("--overwrite", action="store_true",
                        help="Replace a review that already holds judgments.")
    serve = sub.add_parser("serve", help="Judge the pairs in the browser (localhost only).")
    serve.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    serve.add_argument("--frames-index", type=Path, default=DEFAULT_FRAMES_INDEX)
    serve.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    serve.add_argument("--port", type=int, default=8765, help="0 picks a free port.")
    serve.add_argument("--no-browser", action="store_true",
                       help="Only print the URL; do not open a browser.")
    report = sub.add_parser("report", help="Print the over-pruning rate of the judged pairs.")
    report.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ``sample``, ``serve`` or ``report``; return the exit code (see module docstring)."""
    args = parse_args(argv)
    commands = {"sample": _sample, "serve": _serve, "report": _report}
    try:
        return commands[args.command](args)
    except RedundancyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # unknown split, missing file or column, busy port
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _sample(args: argparse.Namespace) -> int:
    """Write the review CSV from the chosen splits; refuse to replace judged work."""
    splits = parse_splits(args.splits)
    if _has_judgments(args.output) and not args.overwrite:
        print(f"ERROR: {args.output} already holds judgments; pass --overwrite to replace it",
              file=sys.stderr)
        return 2
    rows = read_rows(args.index, OUTPUT_COLUMNS, "redundancy index")
    pairs = sample_pairs(rows, args.size, args.seed, splits)
    write_rows_atomic(pairs, args.output, REVIEW_COLUMNS)
    per_split = Counter(row["split"] for row in pairs)
    note = f" (only {len(pairs)} redundant frames available)" if len(pairs) < args.size else ""
    print(f"sampled {len(pairs)} pairs from splits {','.join(splits)} (seed {args.seed})"
          f"{note}: " + ", ".join(f"{s}: {n}" for s, n in sorted(per_split.items())))
    print(f"review written to {args.output.resolve()}")
    print("judge it with: python -m ml.data_cleaning.s02_redundancy.review serve")
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Serve the review page on localhost until Ctrl+C."""
    read_review(args.review)  # fail fast (exit 2) on a missing or malformed review
    store = PairReviewStore(args.review, args.frames_index, args.frames_dir)
    server = make_server(store, port=args.port)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"reviewing {args.review.resolve()} at {url} (localhost only); Ctrl+C to stop",
          flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


def _report(args: argparse.Namespace) -> int:
    """Print the over-pruning rate."""
    for line in report_lines(review_report(read_review(args.review)[1])):
        print(line)
    return 0


def _has_judgments(path: Path) -> bool:
    """Return True when the review CSV at ``path`` exists and any ``judgment`` is filled."""
    if not path.is_file():
        return False
    return any((row.get("judgment") or "").strip() for row in read_table(path)[1])
