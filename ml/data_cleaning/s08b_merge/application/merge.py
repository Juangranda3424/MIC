"""Use case: check the inputs, run the s08 leakage checks on the union, write the merged tree."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ...common.categories import DETECTION_CLASSES
from ...common.csv_io import write_rows_atomic
from ...s08_materialize.application.materialize import OUTPUT_COLUMNS
from ...s08_materialize.domain.config import MaterializeConfig
from ...s08_materialize.domain.leakage import (
    FAIL, PASS, WARN, CheckResult, overall_status, run_checks, split_counts,
)
from ...s08_materialize.domain.selection import SelectedFrame
from ..domain.merge import (
    SourceData, class_errors, collision_errors, merged_frames, source_errors,
)

SCHEMA_VERSION = 1
MERGED_COLUMNS = ["dataset", *OUTPUT_COLUMNS]
_RANK = {PASS: 0, WARN: 1, FAIL: 2}

Placer = Callable[[Path, Path, str], str]


@dataclass
class MergePlan:
    """Blocking input errors, or the merged rows / frames and the combined checks."""

    sources: list[SourceData]
    config: MaterializeConfig
    errors: list[str]
    rows: list[dict]
    frames: list[SelectedFrame]
    checks: list[CheckResult]

    @property
    def blocked(self) -> bool:
        return bool(self.errors) or overall_status(self.checks) == FAIL

    @property
    def status(self) -> str:
        """Worst of the combined checks and every input's own leakage status."""
        if self.errors:
            return FAIL
        statuses = [overall_status(self.checks)]
        statuses += [s.report.get("status", PASS) for s in self.sources]
        return max(statuses, key=lambda s: _RANK.get(s, _RANK[FAIL]))


def combined_config(config: MaterializeConfig) -> MaterializeConfig:
    """The s08 config with ``video_id`` as the only group key (the index has no other).

    Class coverage is always required on the union, whatever the config says:
    inputs may be train-only, the merged dataset may not.
    """
    return replace(config, blocking_group_keys=("video_id",), warning_group_keys=(),
                   require_class_coverage=True)


def plan_merge(sources: list[SourceData], config: MaterializeConfig, marker: str) -> MergePlan:
    """Check every input and, when all are mergeable, run the leakage checks on the union.

    Raises:
        MergeError: A count or pHash in an index cannot be parsed.
    """
    config = combined_config(config)
    errors = [e for s in sources for e in source_errors(s, marker)]
    errors += class_errors(sources)
    if not errors:
        errors += collision_errors(sources)
    if errors:
        return MergePlan(sources, config, errors, [], [], [])
    rows, frames, sha256s, phashes = merged_frames(sources)
    return MergePlan(sources, config, [], rows, frames,
                     run_checks(frames, sha256s, phashes, config))


def write_merge(plan: MergePlan, inputs: dict[str, Path], output: Path, link: str,
                placer: Placer) -> Counter:
    """Place every image and label, write ``materialized_index.csv``; return image link counts.

    The output folder must already be prepared (checked and marked).
    """
    methods = Counter()
    for row in plan.rows:
        source = inputs[row["dataset"]]
        methods[placer(source / row["image_rel_path"], output / row["image_rel_path"], link)] += 1
        placer(source / row["label_rel_path"], output / row["label_rel_path"], link)
    write_rows_atomic(plan.rows, output / "materialized_index.csv", MERGED_COLUMNS)
    return methods


def _source_entry(source: SourceData, frames: list[SelectedFrame]) -> dict:
    report = source.report or {}
    return {"path": source.path, "status": report.get("status"), "frames": len(frames),
            "counts": split_counts(frames),
            "checks": [{key: c.get(key) for key in ("id", "status", "message")}
                       for c in report.get("checks", [])]}


def build_report(plan: MergePlan, mode: str, inputs: dict) -> dict:
    """Return the JSON-ready merged leakage report (``link`` / ``output`` added by the caller)."""
    by_source: dict[str, list[SelectedFrame]] = {s.name: [] for s in plan.sources}
    for row, frame in zip(plan.rows, plan.frames):
        by_source[row["dataset"]].append(frame)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "status": plan.status,
        "inputs": inputs,
        "config": plan.config.to_dict(),
        "selection": {"selected": len(plan.frames), "errors": plan.errors},
        "classes": list(DETECTION_CLASSES),
        "counts": split_counts(plan.frames),
        "checks": [c.to_dict() for c in plan.checks],
        "datasets": {s.name: _source_entry(s, by_source[s.name]) for s in plan.sources},
    }


def summary_lines(plan: MergePlan, report: dict) -> list[str]:
    """Short human summary: per-dataset and per-split counts, one line per check."""
    lines = [f"merged {len(plan.frames)} frames from {len(plan.sources)} datasets"]
    for name, entry in report["datasets"].items():
        lines.append(f"  dataset {name}: {entry['frames']} frames "
                     f"(input leakage status {entry['status']})")
    for split, entry in report["counts"].items():
        boxes = ", ".join(f"{k} {v}" for k, v in entry["boxes"].items()) or "no boxes"
        lines.append(f"  {split}: {entry['images']} images (positive {entry['positive']}, "
                     f"empty {entry['empty']}, negative {entry['negative']}); {boxes}")
    for check in plan.checks:
        lines.append(f"[{check.status.upper()}] {check.id}: {check.message}")
    lines.append(f"leakage status: {plan.status}")
    return lines
