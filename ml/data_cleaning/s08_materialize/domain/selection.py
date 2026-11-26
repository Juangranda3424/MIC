"""Domain: which frames go into the dataset, with their split, label state and boxes.

A frame is selected when its index ``status`` is ``kept`` and, when a
redundancy index is given, its ``selected`` flag is true. Every selected frame
must be ready to train on: a ``positive``, ``empty`` or ``negative`` label
state, boxes consistent with that state, known detection classes and a split
equal to the frozen assignment. Anything else is a blocking issue: the stage
lists them all and writes nothing.

A kept frame whose label state is ``excluded`` (profile ``excluded_labels``,
set by ``s05_import_labels``) is never selected: it gets no image and no label
file, and is counted by its exclusion reason.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ...common.categories import DETECTION_CLASSES
from .errors import MaterializeError

VALID_STATES = ("positive", "empty", "negative")
BLOCKING_STATES = ("unlabeled", "missing_in_labels")
EXCLUDED = "excluded"


@dataclass(frozen=True)
class Box:
    """One box in frame pixels (top-left corner, size) and its unified class."""

    class_name: str
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class SelectedFrame:
    """A frame that goes into the dataset; ``groups`` holds its leakage group values."""

    frame_id: str
    video_id: str
    split: str
    rel_path: str
    width: int
    height: int
    label_state: str
    boxes: tuple[Box, ...]
    groups: dict = field(hash=False)


@dataclass
class Selection:
    """Selected frames (index order), blocking issues ``(frame_id, reason)``, skip
    counts and excluded frames by exclusion reason."""

    frames: list[SelectedFrame]
    errors: list[tuple[str, str]]
    skipped: dict[str, int]
    excluded: dict[str, int] = field(default_factory=dict)


def select_frames(index_rows: list[dict], label_rows: list[dict], box_rows: list[dict],
                  assignment_rows: list[dict], manifest_rows: list[dict],
                  redundancy_rows: list[dict] | None,
                  group_keys: tuple[str, ...]) -> Selection:
    """Select the frames to materialize and collect every blocking issue.

    Group values come from the index row, else the manifest row of the video
    (``subject_id`` lives only in the manifest).

    Raises:
        MaterializeError: A group key is in neither the index nor the manifest,
            or a number in the inputs cannot be parsed.
    """
    _require_group_keys(index_rows, manifest_rows, group_keys)
    manifest = {r["video_id"]: r for r in manifest_rows}
    assigned = {r["video_id"]: r["split"] for r in assignment_rows}
    labels = {r["frame_id"]: r for r in label_rows}
    boxes: dict[str, list[dict]] = defaultdict(list)
    for row in box_rows:
        boxes[row["frame_id"]].append(row)
    selected = (None if redundancy_rows is None else
                {r["frame_id"]: r["selected"].strip().lower() == "true" for r in redundancy_rows})
    frames: list[SelectedFrame] = []
    errors: list[tuple[str, str]] = []
    skipped = {"not_kept": 0, "not_selected": 0}
    excluded: Counter = Counter()
    for row in index_rows:
        frame_id = row["frame_id"]
        if row["status"] != "kept":
            skipped["not_kept"] += 1
            continue
        label = labels.get(frame_id)
        if label is not None and label["label_state"] == EXCLUDED:
            excluded[label["exclusion_reason"] or "(blank)"] += 1
            continue
        if selected is not None:
            if frame_id not in selected:
                errors.append((frame_id, "missing_in_redundancy"))
                continue
            if not selected[frame_id]:
                skipped["not_selected"] += 1
                continue
        reason = _issue(row, labels.get(frame_id), boxes.get(frame_id, []), assigned)
        if reason:
            errors.append((frame_id, reason))
            continue
        video = manifest.get(row["video_id"], {})
        frames.append(SelectedFrame(
            frame_id=frame_id, video_id=row["video_id"], split=row["split"],
            rel_path=row["rel_path"], width=_int(row["width"], frame_id),
            height=_int(row["height"], frame_id),
            label_state=labels[frame_id]["label_state"],
            boxes=tuple(_box(b) for b in boxes.get(frame_id, [])),
            groups={key: (row[key] if key in row else video.get(key, "")).strip()
                    for key in group_keys}))
    return Selection(frames, errors, skipped, dict(sorted(excluded.items())))


def _issue(row: dict, label: dict | None, boxes: list[dict],
           assigned: dict[str, str]) -> str | None:
    """Return the blocking reason of one kept, selected frame, or None."""
    if row["video_id"] not in assigned:
        return "not_in_assignment"
    if assigned[row["video_id"]] != row["split"]:
        return "split_mismatch"
    if label is None:
        return "absent_from_labels"
    state = label["label_state"]
    if state in BLOCKING_STATES:
        return state
    if state not in VALID_STATES:
        return "invalid_label_state"
    if (state == "positive") != bool(boxes) or str(len(boxes)) != label["box_count"].strip():
        return "box_count_mismatch"
    if any(b["class_name"] not in DETECTION_CLASSES for b in boxes):
        return "unknown_class"
    return None


def _require_group_keys(index_rows: list[dict], manifest_rows: list[dict],
                        group_keys: tuple[str, ...]) -> None:
    columns = set(index_rows[0]) if index_rows else set()
    columns |= set(manifest_rows[0]) if manifest_rows else set()
    missing = [key for key in group_keys if key not in columns]
    if missing:
        raise MaterializeError(f"group keys not in the frames index or the manifest: "
                               f"{', '.join(missing)}")


def _box(row: dict) -> Box:
    what = f"box of {row['frame_id']}"
    return Box(row["class_name"], _float(row["x_min"], what), _float(row["y_min"], what),
               _float(row["width"], what), _float(row["height"], what))


def _float(value: str, what: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MaterializeError(f"{what}: not a number: {value!r}") from exc


def _int(value: str, what: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise MaterializeError(f"{what}: not an integer: {value!r}") from exc
