"""Application: the "assign splits" use case (assign, check, freeze, summarize)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from ..domain.assignment import (
    assign_rows, check_category_coverage, check_frozen_test, check_hash_leakage,
    excluded_videos, leakage_warnings, snapshot_test_set,
)
from ..domain.config import SPLITS, SplitConfig


@dataclass
class SplitResult:
    """Outcome of a successful split run."""

    rows: list[dict]
    skipped: dict
    warnings: list[str]
    excluded: dict = field(default_factory=dict)  # video_id -> exclusion reason


def assign_splits(manifest_rows: Iterable[Mapping], config: SplitConfig) -> SplitResult:
    """Assign rows to splits and run every check; any failing check stops the run.

    Checks, in order: unassigned groups, category coverage (skipped when the
    config sets ``require_category_coverage`` to false), sha256 leakage and,
    when the config is frozen, the frozen test set.

    Args:
        manifest_rows: Rows read from manifest.csv.
        config: Validated split config.

    Returns:
        The assigned rows, skipped counts and non-fatal warnings.

    Raises:
        SplitError: The first failing check.
    """
    manifest_rows = list(manifest_rows)
    assigned, skipped = assign_rows(manifest_rows, config)
    excluded = excluded_videos(manifest_rows)
    if config.require_category_coverage:
        check_category_coverage(assigned)
    check_hash_leakage(assigned)
    check_frozen_test(assigned, config, excluded)
    return SplitResult(assigned, skipped, leakage_warnings(assigned), excluded)


def freeze_test(config: SplitConfig, result: SplitResult) -> SplitConfig:
    """Return ``config`` with ``frozen_test`` set to the test set of ``result``."""
    return replace(config, frozen_test=snapshot_test_set(result.rows))


def unfreeze_test(config: SplitConfig) -> SplitConfig:
    """Return ``config`` with the frozen test set cleared."""
    return replace(config, frozen_test=None)


def summary_lines(result: SplitResult) -> list[str]:
    """Return the human-readable run summary, one line per item.

    Lines: assigned total, skipped counts (and excluded videos by reason),
    videos and percentage per split, and per split x category counts.
    """
    total = len(result.rows)
    per_split = Counter(r["split"] for r in result.rows)
    lines = [f"assigned: {total}", f"skipped (not assignable): {result.skipped}"]
    if result.excluded:
        reasons = Counter(result.excluded.values())
        lines.append(f"excluded by reason: {dict(sorted(reasons.items()))}")
    for split in SPLITS:
        share = 100 * per_split[split] / total if total else 0.0
        lines.append(f"{split}: {per_split[split]} ({share:.1f}%)")
    for split in SPLITS:
        cats = Counter(r["category"] for r in result.rows if r["split"] == split)
        lines.append(f"{split} by category: {dict(sorted(cats.items()))}")
    return lines
