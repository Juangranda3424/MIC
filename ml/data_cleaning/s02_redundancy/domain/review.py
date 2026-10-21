"""Domain: hand review of redundant pairs (seeded sample, judgments, over-pruning rate).

Each pair is a frame marked redundant and the representative it would be
dropped for. A reviewer judges ``same`` (the drop loses nothing) or
``different`` (the drop would lose information). The share judged
``different`` is the over-pruning rate. No I/O.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .errors import RedundancyError

REVIEW_COLUMNS = ["pair_id", "frame_id", "representative_frame_id", "video_id", "split",
                  "judgment"]
SAME = "same"
DIFFERENT = "different"
JUDGMENTS = (SAME, DIFFERENT)


@dataclass(frozen=True)
class ReviewReport:
    """Counts of the judged review; ``over_pruning_rate`` is None when nothing is judged."""

    pairs: int
    judged: int
    same: int
    different: int

    @property
    def over_pruning_rate(self) -> float | None:
        return self.different / self.judged if self.judged else None


def sample_pairs(index_rows: list[dict], size: int, seed: int,
                 splits: tuple[str, ...]) -> list[dict]:
    """Draw up to ``size`` redundant frames of ``splits`` as review pairs, seeded.

    Rows are sorted by ``frame_id`` first, so the draw does not depend on the
    input order. When fewer redundant frames exist, all of them are returned.

    Raises:
        RedundancyError: ``size`` < 1, or no redundant frame in ``splits``.
    """
    if size < 1:
        raise RedundancyError(f"sample size must be >= 1, got {size}")
    pool = sorted((row for row in index_rows
                   if row["redundant"] == "true" and row["split"] in splits),
                  key=lambda row: row["frame_id"])
    if not pool:
        raise RedundancyError(f"no redundant frames in splits {', '.join(splits)}")
    drawn = random.Random(seed).sample(pool, min(size, len(pool)))
    return [{"pair_id": f"p{number:03d}", "frame_id": row["frame_id"],
             "representative_frame_id": row["representative_frame_id"],
             "video_id": row["video_id"], "split": row["split"], "judgment": ""}
            for number, row in enumerate(drawn, start=1)]


def normalize_judgment(text: str) -> str:
    """Return ``same``, ``different`` or ``""`` (cleared); case-insensitive, trimmed.

    Raises:
        RedundancyError: Any other value.
    """
    value = text.strip().lower()
    if value and value not in JUDGMENTS:
        raise RedundancyError(f"invalid judgment {text!r}: use {' or '.join(JUDGMENTS)} "
                              "(or empty to clear)")
    return value


def apply_judgment(rows: list[dict], pair_id: object,
                   judgment: object) -> tuple[list[dict], str]:
    """Return a copy of the review rows with ``pair_id`` judged, and the stored value.

    Raises:
        RedundancyError: Non-string fields, unknown pair or invalid judgment.
    """
    if not isinstance(pair_id, str) or not isinstance(judgment, str):
        raise RedundancyError("pair_id and judgment must be strings")
    value = normalize_judgment(judgment)
    if not any(row["pair_id"] == pair_id for row in rows):
        raise RedundancyError(f"unknown pair_id {pair_id!r}")
    updated = [dict(row, judgment=value) if row["pair_id"] == pair_id else dict(row)
               for row in rows]
    return updated, value


def review_report(rows: list[dict]) -> ReviewReport:
    """Count the judgments of the review rows.

    Raises:
        RedundancyError: Invalid judgments (every offending pair_id listed).
    """
    values, invalid = [], []
    for row in rows:
        try:
            values.append(normalize_judgment(row["judgment"] or ""))
        except RedundancyError:
            invalid.append(row["pair_id"])
    if invalid:
        raise RedundancyError(f"invalid judgments for pairs: {', '.join(invalid)} "
                              f"(use {' or '.join(JUDGMENTS)})")
    same = values.count(SAME)
    different = values.count(DIFFERENT)
    return ReviewReport(pairs=len(rows), judged=same + different, same=same,
                        different=different)
