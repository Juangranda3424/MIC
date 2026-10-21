"""Use case: the hand review of redundant pairs (page items and the over-pruning report)."""

from __future__ import annotations

from ..domain.review import ReviewReport

ITEM_COLUMNS = ("pair_id", "frame_id", "representative_frame_id", "video_id", "judgment")


def review_items(review_rows: list[dict]) -> list[dict]:
    """Return what the review page needs per pair, in CSV order."""
    return [{col: row[col] or "" for col in ITEM_COLUMNS} for row in review_rows]


def report_lines(report: ReviewReport) -> list[str]:
    """Return the over-pruning report: the share of judged pairs that were ``different``."""
    unjudged = report.pairs - report.judged
    rate = report.over_pruning_rate
    if rate is None:
        return [f"over-pruning rate: n/a (0 of {report.pairs} pairs judged)"]
    return [
        f"over-pruning rate: {100 * rate:.1f}% ({report.different} of {report.judged} "
        f"judged pairs different)",
        f"pairs: {report.pairs}, same: {report.same}, different: {report.different}, "
        f"{unjudged} unjudged",
    ]
