"""Use case: join the curation outputs, compute the quality metrics and evaluate the gates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ...common.splits import KNOWN_SPLITS
from ..domain import metrics as m
from ..domain.config import QualityConfig
from ..domain.errors import QualityError
from ..domain.gates import GateResult, blocking_failed, evaluate_gates, gate_summary
from ..domain.records import BoxRecord, FrameRecord
from ..ports import EdgeMeter

SCHEMA_VERSION = 1
INDEX_COLUMNS = ["frame_id", "video_id", "split", "category", "camera_id", "location_id",
                 "rel_path", "width", "height", "luma_mean", "status", "discard_reason"]
MANIFEST_COLUMNS = ["video_id", "subject_id"]  # environment is optional
ASSIGNMENT_COLUMNS = ["video_id", "split"]
# exclusion_reason is required so labels written before exclusions are rejected
LABEL_FRAME_COLUMNS = ["frame_id", "label_state", "box_count", "exclusion_reason"]
BOX_COLUMNS = ["frame_id", "split", "class_name", "x_min", "y_min", "width", "height",
               "img_width", "img_height"]
REDUNDANCY_COLUMNS = ["frame_id", "redundant", "selected"]
COVERAGE_DIMENSIONS = ("category", "camera_id", "location_id", "subject_id", "environment")
METRICS_KEYS = ("schema_version", "inputs", "counts", "coverage", "sufficiency",
                "background_share", "boxes", "lighting", "background_complexity", "integrity",
                "process", "annotation_quality", "onp_weapon_overlap")
EXCLUDED = "excluded"  # label state written by s05_import_labels
ANONYMIZATION_NOTE = "NOT DONE: exports contain faces; not for delivery"
ANNOTATION_NOTE = "not measured yet (needs stage 4/6: annotation guide and label audit)"


@dataclass(frozen=True)
class QualityInputs:
    """Rows of every input; optional inputs are None when not given."""

    index_rows: list[dict]
    manifest_rows: list[dict]
    assignment_rows: list[dict]
    label_frame_rows: list[dict]
    box_rows: list[dict]
    label_meta: dict | None
    redundancy_rows: list[dict] | None
    extract_flags: dict | None
    frames_dir: Path
    sources: dict = field(default_factory=dict)


@dataclass
class QualityResult:
    """Metrics mapping (JSON-ready, gates included) and the gate results."""

    metrics: dict
    gates: list[GateResult]

    @property
    def blocking_failed(self) -> bool:
        return blocking_failed(self.gates)


def _float(value: str, what: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise QualityError(f"{what}: not a number: {value!r}") from exc


def _int(value: str, what: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise QualityError(f"{what}: not an integer: {value!r}") from exc


def _boxes(rows: list[dict]) -> list[BoxRecord]:
    boxes = []
    for row in rows:
        what = f"box of {row['frame_id']}"
        boxes.append(BoxRecord(
            frame_id=row["frame_id"], split=row["split"], class_name=row["class_name"],
            x=_float(row["x_min"], what), y=_float(row["y_min"], what),
            width=_float(row["width"], what), height=_float(row["height"], what),
            img_width=_int(row["img_width"], what), img_height=_int(row["img_height"], what),
            original_class=row.get("original_class") or ""))
    return boxes


def _join(inputs: QualityInputs,
          checks: dict[str, list[str]]) -> tuple[list[FrameRecord], list[tuple[str, str]]]:
    """Kept index frames joined with manifest, labels and redundancy; record join errors.

    Returns:
        ``(frames, excluded)``: excluded frames take part in no check or
        metric and are listed apart as ``(video_id, exclusion_reason)``.
    """
    manifest = {r["video_id"]: r for r in inputs.manifest_rows}
    labels = {r["frame_id"]: r for r in inputs.label_frame_rows}
    selected = ({r["frame_id"]: r["selected"].strip().lower() != "false"
                 for r in inputs.redundancy_rows} if inputs.redundancy_rows is not None else {})
    assigned = {r["video_id"]: r["split"] for r in inputs.assignment_rows}
    kept = [r for r in inputs.index_rows if r["status"] == "kept"]
    frames, excluded = [], []
    for row in kept:
        frame_id = row["frame_id"]
        video = manifest.get(row["video_id"], {})
        label = labels.get(frame_id)
        if label is not None and label["label_state"] == EXCLUDED:
            excluded.append((row["video_id"], label["exclusion_reason"] or m.BLANK))
            continue
        if label is None:
            checks["frames_without_labels"].append(frame_id)
        if assigned.get(row["video_id"]) != row["split"]:
            checks["split_mismatch"].append(frame_id)
        if not (inputs.frames_dir / row["rel_path"]).is_file():
            checks["missing_files"].append(frame_id)
        luma = row.get("luma_mean", "").strip()
        frames.append(FrameRecord(
            frame_id=frame_id, video_id=row["video_id"], split=row["split"],
            category=row["category"], camera_id=row["camera_id"],
            location_id=row["location_id"], subject_id=video.get("subject_id", ""),
            environment=video.get("environment", ""),
            label_state=label["label_state"] if label else "",
            box_count=_int(label["box_count"], frame_id) if label else 0,
            luma_mean=_float(luma, frame_id) if luma else None,
            selected=selected.get(frame_id, True),
            width=_int(row["width"], frame_id), height=_int(row["height"], frame_id)))
    kept_ids = {r["frame_id"] for r in kept}
    checks["labels_unknown_frames"] += [r["frame_id"] for r in inputs.label_frame_rows
                                        if r["frame_id"] not in kept_ids]
    return frames, excluded


def _excluded_counts(excluded: list[tuple[str, str]]) -> dict:
    return {"frames": len(excluded), "videos": len({video for video, _ in excluded}),
            "by_reason": dict(sorted(Counter(reason for _, reason in excluded).items()))}


def _complexity(frames: list[FrameRecord], inputs: QualityInputs, meter: EdgeMeter | None,
                checks: dict[str, list[str]]) -> dict:
    if meter is None:
        return {"measured": False, "note": "run with --image-metrics to measure edge density"}
    rel = {r["frame_id"]: r["rel_path"] for r in inputs.index_rows}
    values = []
    missing = set(checks["missing_files"])
    for f in frames:
        if f.frame_id in missing:
            continue
        try:
            values.append((f, meter(inputs.frames_dir / rel[f.frame_id])))
        except (OSError, ValueError):
            checks["unreadable_frames"].append(f.frame_id)
    return {"measured": True, "metric": "edge density (fraction of pixels above the "
                                        "gradient threshold)",
            "overall": m.distribution(v for _, v in values),
            "per_split": {s: m.distribution(v for f, v in values if f.split == s)
                          for s in KNOWN_SPLITS},
            "per_camera": m.group_distribution((f.camera_id or m.BLANK, v) for f, v in values)}


def _process(inputs: QualityInputs, frames: list[FrameRecord]) -> dict:
    flags = inputs.extract_flags
    calibrated = None if flags is None else any(v is not None for v in flags.values())
    rows = inputs.redundancy_rows
    redundancy = {"given": rows is not None}
    if rows is not None:
        redundancy.update({
            "redundant": sum(r["redundant"].strip().lower() == "true" for r in rows),
            "not_selected": sum(not f.selected for f in frames),
            "applied": any(not f.selected for f in frames)})
    return {"flags": {"calibrated": calibrated, "thresholds": flags},
            "redundancy": redundancy,
            "anonymization": {"done": False, "note": ANONYMIZATION_NOTE}}


def build_quality(inputs: QualityInputs, config: QualityConfig,
                  edge_meter: EdgeMeter | None = None) -> QualityResult:
    """Compute every metric and evaluate the gates.

    Raises:
        QualityError: A numeric column holds a non-number.
    """
    checks: dict[str, list[str]] = {name: [] for name in (
        "missing_files", "unreadable_frames", "frames_without_labels", "labels_unknown_frames",
        "unknown_box_frames", "out_of_bounds_boxes", "box_count_mismatch", "unlabeled_frames",
        "missing_in_labels", "split_mismatch")}
    frames, excluded = _join(inputs, checks)
    labelled = [f for f in frames if f.label_state]
    boxes = _boxes(inputs.box_rows)
    checks["unknown_box_frames"] += m.unknown_box_frames(labelled, boxes)
    checks["out_of_bounds_boxes"] += m.out_of_bounds_boxes(boxes)
    checks["box_count_mismatch"] += m.box_count_mismatches(labelled, boxes)
    # frames dropped by redundancy never reach the dataset nor the ONP review
    checks["unlabeled_frames"] += m.frames_in_state([f for f in frames if f.selected],
                                                    "unlabeled")
    checks["missing_in_labels"] += m.frames_in_state(frames, "missing_in_labels")
    complexity = _complexity(frames, inputs, edge_meter, checks)
    discarded = Counter(r["discard_reason"] or "(none)" for r in inputs.index_rows
                        if r["status"] != "kept")
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "inputs": {**inputs.sources,
                   "labels_version": (inputs.label_meta or {}).get("version")},
        "counts": {"frames": len(frames), "videos": len({f.video_id for f in frames}),
                   "boxes": len(boxes), "selected_frames": sum(f.selected for f in frames),
                   "label_states": dict(sorted(Counter(f.label_state or "(none)"
                                                       for f in frames).items())),
                   "excluded": _excluded_counts(excluded)},
        "coverage": {dim: m.coverage(frames, boxes, dim) for dim in COVERAGE_DIMENSIONS
                     if any(getattr(f, dim) for f in frames)},
        "sufficiency": m.class_sufficiency(frames, boxes, config.min_images_per_class,
                                           config.min_instances_per_class),
        "background_share": m.background_share(frames, config.background_min_pct,
                                               config.background_max_pct),
        "background_target_pct": [config.background_min_pct, config.background_max_pct],
        "boxes": m.box_geometry(boxes, config.tiny_min_side_px, config.tiny_imgsz,
                                max_relative_area=config.tiny_max_relative_area),
        "lighting": m.lighting(frames),
        "background_complexity": complexity,
        "integrity": m.integrity_summary(checks, dict(discarded)),
        "process": _process(inputs, frames),
        "annotation_quality": {"measured": False, "status": ANNOTATION_NOTE},
        # the ONP review covers only selected frames (L18)
        "onp_weapon_overlap": m.onp_weapon_overlap([f for f in labelled if f.selected], boxes,
                                                   config.onp_overlap_iou),
    }
    gates = evaluate_gates(metrics, config)
    metrics["gates"] = [g.to_dict() for g in gates]
    metrics["gate_summary"] = gate_summary(gates)
    return QualityResult(metrics=metrics, gates=gates)


def summary_lines(result: QualityResult) -> list[str]:
    """Human summary: counts, background share, sufficiency gap, tiny boxes, luma,
    integrity, ONP/weapon overlap, gates."""
    mt = result.metrics
    counts = mt["counts"]
    lines = [f"frames {counts['frames']} in {counts['videos']} videos, boxes {counts['boxes']}, "
             f"selected frames {counts['selected_frames']}"]
    excluded = counts["excluded"]
    if excluded["frames"]:
        reasons = ", ".join(f"{k} {v}" for k, v in excluded["by_reason"].items())
        lines.append(f"excluded frames: {excluded['frames']} in {excluded['videos']} videos "
                     f"({reasons}), not measured")
    for split, share in mt["background_share"].items():
        lines.append(f"background {split}: {share['background']}/{share['frames']} "
                     f"({share['pct']}%)")
    for name, data in mt["sufficiency"].items():
        train = data["per_split"]["train"]
        lines.append(f"sufficiency {name}: train {train['images']} images / "
                     f"{train['instances']} instances, gap {data['gap_images']} / "
                     f"{data['gap_instances']}")
    tiny = mt["boxes"]["tiny"]
    lines.append(f"tiny boxes: {tiny['count']} ({tiny['pct']}%)")
    light = mt["lighting"]
    lines.append(f"luma: mean {light['overall']['mean']}, std between frames "
                 f"{light['overall']['std']}, std between videos "
                 f"{light['between_videos']['all']['std']}")
    lines.append(f"integrity errors: {mt['integrity']['total_errors']}")
    overlap = mt["onp_weapon_overlap"]
    head = f"onp/weapon overlap (IoU >= {overlap['iou_threshold']}): "
    if overlap["applicable"]:
        splits = ", ".join(f"{s} {n}" for s, n in overlap["per_split"].items())
        lines.append(f"{head}{overlap['pairs']} pair(s) in {overlap['frames']} frame(s) "
                     f"({splits})")
    else:
        lines.append(f"{head}not applicable (no objeto_no_peligroso boxes)")
    summary = mt["gate_summary"]
    lines.append(f"gates: {summary['passed']} pass, {summary['warnings']} warn, "
                 f"{summary['blocking_failed']} blocking fail")
    for gate in result.gates:
        lines.append(f"  [{gate.status.upper()}] {gate.id} ({gate.severity}): {gate.detail}")
    return lines
