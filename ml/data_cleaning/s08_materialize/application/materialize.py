"""Use case: select frames, fingerprint them, run the leakage checks, write the YOLO tree."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ...common.categories import DETECTION_CLASSES
from ...common.csv_io import write_rows_atomic
from ..domain.config import MaterializeConfig
from ..domain.leakage import CheckResult, overall_status, run_checks, split_counts
from ..domain.selection import Selection, SelectedFrame, select_frames
from ..domain.yolo import label_text

SCHEMA_VERSION = 1
INDEX_COLUMNS = ["frame_id", "video_id", "split", "rel_path", "width", "height", "status"]
MANIFEST_COLUMNS = ["video_id"]
ASSIGNMENT_COLUMNS = ["video_id", "split"]
# exclusion_reason is required so labels written before exclusions are rejected
LABEL_FRAME_COLUMNS = ["frame_id", "label_state", "box_count", "exclusion_reason"]
BOX_COLUMNS = ["frame_id", "class_name", "x_min", "y_min", "width", "height"]
REDUNDANCY_COLUMNS = ["frame_id", "selected"]
OUTPUT_COLUMNS = (["frame_id", "video_id", "split", "label_state", "box_count"]
                  + [f"n_{name}" for name in DETECTION_CLASSES]
                  + ["image_rel_path", "label_rel_path", "sha256", "phash"])
LISTED_ERRORS = 20  # frame ids listed per reason on the console

Fingerprinter = Callable[[Path], tuple[str, int]]
Placer = Callable[[Path, Path, str], str]
Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class MaterializeInputs:
    """Rows of every input; ``redundancy_rows`` is None when no redundancy index is given."""

    index_rows: list[dict]
    label_rows: list[dict]
    box_rows: list[dict]
    assignment_rows: list[dict]
    manifest_rows: list[dict]
    redundancy_rows: list[dict] | None
    frames_dir: Path
    sources: dict = field(default_factory=dict)


@dataclass
class Plan:
    """Selection, per-frame fingerprints (aligned with the selected frames) and checks."""

    selection: Selection
    sha256s: list[str]
    phashes: list[int]
    checks: list[CheckResult]

    @property
    def blocked(self) -> bool:
        return bool(self.selection.errors) or overall_status(self.checks) == "fail"

    @property
    def status(self) -> str:
        return "fail" if self.selection.errors else overall_status(self.checks)


def plan_dataset(inputs: MaterializeInputs, config: MaterializeConfig,
                 fingerprinter: Fingerprinter, progress: Progress | None = None) -> Plan:
    """Select the frames and, when the selection is clean, fingerprint and check them.

    Raises:
        MaterializeError: Invalid group keys or numbers in the inputs.
        OSError: A selected frame cannot be read.
    """
    selection = select_frames(inputs.index_rows, inputs.label_rows, inputs.box_rows,
                              inputs.assignment_rows, inputs.manifest_rows,
                              inputs.redundancy_rows, config.group_keys)
    if selection.errors:
        return Plan(selection, [], [], [])
    sha256s, phashes = [], []
    for number, frame in enumerate(selection.frames, 1):
        digest, value = fingerprinter(inputs.frames_dir / frame.rel_path)
        sha256s.append(digest)
        phashes.append(value)
        if progress:
            progress(number, len(selection.frames))
    return Plan(selection, sha256s, phashes,
                run_checks(selection.frames, sha256s, phashes, config))


def write_dataset(plan: Plan, frames_dir: Path, output: Path, link: str,
                  placer: Placer) -> tuple[list[dict], Counter]:
    """Write images, labels and ``materialized_index.csv``; return the rows and link counts.

    The output folder must already be prepared (checked and marked).
    """
    rows, methods = [], Counter()
    for frame, digest, value in zip(plan.selection.frames, plan.sha256s, plan.phashes):
        src = frames_dir / frame.rel_path
        image_rel = f"images/{frame.split}/{frame.frame_id}{src.suffix.lower()}"
        label_rel = f"labels/{frame.split}/{frame.frame_id}.txt"
        methods[placer(src, output / image_rel, link)] += 1
        label_path = output / label_rel
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(label_text(frame.boxes, frame.width, frame.height),
                              encoding="utf-8")
        rows.append(_index_row(frame, image_rel, label_rel, digest, value))
    write_rows_atomic(rows, output / "materialized_index.csv", OUTPUT_COLUMNS)
    return rows, methods


def _index_row(frame: SelectedFrame, image_rel: str, label_rel: str, digest: str,
               value: int) -> dict:
    classes = Counter(box.class_name for box in frame.boxes)
    row = {"frame_id": frame.frame_id, "video_id": frame.video_id, "split": frame.split,
           "label_state": frame.label_state, "box_count": len(frame.boxes)}
    row.update({f"n_{name}": classes.get(name, 0) for name in DETECTION_CLASSES})
    row.update({"image_rel_path": image_rel, "label_rel_path": label_rel, "sha256": digest,
                "phash": f"{value:016x}"})
    return row


def build_report(plan: Plan, config: MaterializeConfig, mode: str, sources: dict) -> dict:
    """Return the JSON-ready leakage report (``link`` / ``output`` are added by the caller)."""
    selection = plan.selection
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "status": plan.status,
        "inputs": sources,
        "config": config.to_dict(),
        "selection": {"selected": len(selection.frames), "skipped": selection.skipped,
                      "excluded": selection.excluded,
                      "errors": [{"frame_id": f, "reason": r} for f, r in selection.errors]},
        "classes": list(DETECTION_CLASSES),
        "counts": split_counts(selection.frames),
        "checks": [c.to_dict() for c in plan.checks],
    }


def error_lines(plan: Plan) -> list[str]:
    """Blocking selection issues grouped by reason (first frame ids of each)."""
    by_reason: dict[str, list[str]] = defaultdict(list)
    for frame_id, reason in plan.selection.errors:
        by_reason[reason].append(frame_id)
    lines = [f"{len(plan.selection.errors)} selected frame(s) are not ready to train on:"]
    for reason, ids in sorted(by_reason.items()):
        more = f" (+{len(ids) - LISTED_ERRORS} more)" if len(ids) > LISTED_ERRORS else ""
        lines.append(f"  {reason}: {len(ids)}: {', '.join(ids[:LISTED_ERRORS])}{more}")
    return lines


def summary_lines(plan: Plan) -> list[str]:
    """Short human summary: per-split counts and one line per check."""
    lines = [f"selected {len(plan.selection.frames)} frames "
             f"(skipped: {plan.selection.skipped['not_kept']} not kept, "
             f"{plan.selection.skipped['not_selected']} not selected by redundancy)"]
    excluded = plan.selection.excluded
    if excluded:
        reasons = ", ".join(f"{k} {v}" for k, v in excluded.items())
        lines.append(f"excluded: {sum(excluded.values())} frames ({reasons})")
    for split, entry in split_counts(plan.selection.frames).items():
        boxes = ", ".join(f"{k} {v}" for k, v in entry["boxes"].items()) or "no boxes"
        lines.append(f"  {split}: {entry['images']} images (positive {entry['positive']}, "
                     f"empty {entry['empty']}, negative {entry['negative']}); {boxes}")
    for check in plan.checks:
        lines.append(f"[{check.status.upper()}] {check.id}: {check.message}")
    lines.append(f"leakage status: {plan.status}")
    return lines
