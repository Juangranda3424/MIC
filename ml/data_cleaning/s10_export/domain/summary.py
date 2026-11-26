"""Dataset summaries for the card and the export metadata.

``count_index``: images per split x label state and boxes per class, from
``materialized_index.csv``. ``capture_summary``: cameras, locations, subjects,
resolutions and frame rates of the videos that made it into the dataset,
from the stage-0 manifest, plus the videos excluded at registration by reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from .data_yaml import SPLITS

LABEL_STATES = ("positive", "empty", "negative")
MANIFEST_COLUMNS = ["video_id", "camera_id", "location_id", "subject_id", "fps", "width",
                    "height"]


def count_index(rows: Iterable[dict], classes: Sequence[str]) -> dict[str, dict]:
    """Return ``{split: {images, label_states: {state: n}, boxes: {class: n}}}`` in split order."""
    counts = {split: {"images": 0, "label_states": dict.fromkeys(LABEL_STATES, 0),
                      "boxes": dict.fromkeys(classes, 0)} for split in SPLITS}
    for row in rows:
        split = counts[row["split"]]
        split["images"] += 1
        state = row["label_state"]
        split["label_states"][state] = split["label_states"].get(state, 0) + 1
        for name in classes:
            split["boxes"][name] += int(row.get(f"n_{name}") or 0)
    return counts


def _fps_text(value: str) -> str:
    """``25.0`` -> ``25``; other values keep up to 3 decimals."""
    try:
        number = float(value)
    except ValueError:
        return value or "unknown"
    return f"{number:.3f}".rstrip("0").rstrip(".")


def _sorted(counter: Counter) -> dict[str, int]:
    return dict(sorted(counter.items()))


def capture_summary(manifest_rows: Iterable[dict], video_ids: set[str]) -> dict:
    """Summarize capture conditions of ``video_ids`` from the manifest rows.

    ``excluded_videos`` counts every ``excluded`` manifest row by reason.
    """
    manifest_rows = list(manifest_rows)
    rows = [row for row in manifest_rows if row["video_id"] in video_ids]
    return {
        "videos": len(rows),
        "missing_in_manifest": len(video_ids - {row["video_id"] for row in rows}),
        "cameras": _sorted(Counter(row["camera_id"] or "unknown" for row in rows)),
        "locations": _sorted(Counter(row["location_id"] or "unknown" for row in rows)),
        "subjects": _sorted(Counter(row["subject_id"] or "unknown" for row in rows)),
        "resolutions": _sorted(Counter(f"{row['width']}x{row['height']}" for row in rows)),
        "fps": _sorted(Counter(_fps_text(row["fps"]) for row in rows)),
        "excluded_videos": _sorted(Counter(
            row.get("exclusion_reason") or "unknown" for row in manifest_rows
            if row.get("status") == "excluded")),
    }
