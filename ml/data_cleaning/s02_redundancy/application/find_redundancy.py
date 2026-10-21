"""Use case: near-duplicate groups per video from frames_index.csv, plus summary lines.

Only frames with status ``kept`` take part. Each video is walked in
``source_frame`` order; an unreadable frame is reported as a failure and
stands alone in its own group (it also cuts the run, so its neighbours are
never compared across it). Flag, don't delete: nothing is removed from disk.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..domain.config import RedundancyConfig
from ..domain.grouping import FrameFeatures, GroupDecision, group_frames, in_windows
from ..domain.phash import phash
from ..ports import FeatureLoader

INDEX_COLUMNS = ["frame_id", "video_id", "split", "source_frame", "t_s", "rel_path",
                 "sharpness", "status"]
OUTPUT_COLUMNS = [
    "frame_id", "video_id", "split", "group_id", "representative_frame_id",
    "is_representative", "hamming_to_rep", "mse_to_rep", "in_event_window", "redundant",
    "reason", "selected",
]
KEPT = "kept"  # frames_index status written by s01_extract
REASON_NEAR_DUPLICATE = "near_duplicate"
TOP_VIDEOS = 10

Windows = dict[str, list[tuple[float, float]]]
ProgressHook = Callable[[int, int, str, int], None]


@dataclass
class RedundancyResult:
    """Index rows (OUTPUT_COLUMNS, string values), failures and the event windows used."""

    rows: list[dict] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    windows: Windows | None = None

    @property
    def protected(self) -> int:
        """Frames inside an event window (never redundant)."""
        return sum(row["in_event_window"] == "true" for row in self.rows)


def find_redundancy(index_rows: list[dict], frames_dir: Path, config: RedundancyConfig,
                    loader: FeatureLoader, windows: Windows | None = None,
                    on_video: ProgressHook | None = None) -> RedundancyResult:
    """Group the kept frames of every video and decide which ones are redundant.

    Args:
        index_rows: frames_index.csv rows (INDEX_COLUMNS required).
        frames_dir: Root that ``rel_path`` is relative to.
        config: Thresholds, thumbnail size and the ``apply`` switch.
        loader: Loads ``(hash_input, thumb)`` per frame; inject a fake in tests.
        windows: ``{video_id: [(start_s, end_s)]}``, or None when no event
            windows were provided (no frame is protected).
        on_video: Optional ``(number, total, video_id, frames)`` progress hook.

    Raises:
        ValueError: A ``source_frame``, ``t_s`` or ``sharpness`` is not numeric.
    """
    videos: dict[str, list[dict]] = defaultdict(list)
    for row in index_rows:
        if row["status"] == KEPT:
            videos[row["video_id"]].append(row)
    result = RedundancyResult(windows=windows)
    for number, (video_id, frames) in enumerate(videos.items(), start=1):
        frames.sort(key=lambda row: int(row["source_frame"]))
        spans = (windows or {}).get(video_id, [])
        result.rows.extend(_video_rows(video_id, frames, spans, frames_dir, config, loader,
                                       result.failures))
        if on_video:
            on_video(number, len(videos), video_id, len(frames))
    return result


def _video_rows(video_id: str, frames: list[dict], spans: list[tuple[float, float]],
                frames_dir: Path, config: RedundancyConfig, loader: FeatureLoader,
                failures: list[str]) -> list[dict]:
    """Return the output rows of one video; unreadable frames are appended to ``failures``."""
    rows: list[dict] = []
    run: list[tuple[dict, FrameFeatures]] = []
    groups = 0

    def flush() -> None:
        nonlocal groups
        decisions = group_frames([features for _, features in run], config.max_hamming,
                                 config.max_mse)
        for (row, _), decision in zip(run, decisions):
            rows.append(_output_row(row, video_id, groups + decision.group, decision, config))
        groups += len({decision.group for decision in decisions})
        run.clear()

    for row in frames:
        protected = in_windows(float(row["t_s"]), spans)
        try:
            hash_input, thumb = loader(frames_dir / row["rel_path"], config.thumb_size)
        except OSError as exc:
            failures.append(f"{row['frame_id']}: {exc}")
            flush()
            rows.append(_output_row(row, video_id, groups, None, config, protected))
            groups += 1
            continue
        run.append((row, FrameFeatures(frame_id=row["frame_id"],
                                       sharpness=float(row["sharpness"]),
                                       phash=phash(hash_input), thumb=thumb,
                                       in_event_window=protected)))
    flush()
    return rows


def _output_row(row: dict, video_id: str, group: int, decision: GroupDecision | None,
                config: RedundancyConfig, protected: bool = False) -> dict:
    """Format one output row; ``decision`` None is an unreadable frame alone in its group."""
    redundant = decision.redundant if decision else False
    return {
        "frame_id": row["frame_id"],
        "video_id": video_id,
        "split": row["split"],
        "group_id": f"{video_id}_g{group:04d}",
        "representative_frame_id": (decision.representative_frame_id if decision
                                    else row["frame_id"]),
        "is_representative": _flag(decision.is_representative if decision else True),
        "hamming_to_rep": str(decision.hamming_to_rep) if decision else "",
        "mse_to_rep": f"{decision.mse_to_rep:.3f}" if decision else "",
        "in_event_window": _flag(decision.in_event_window if decision else protected),
        "redundant": _flag(redundant),
        "reason": REASON_NEAR_DUPLICATE if redundant else "",
        "selected": _flag(not (config.apply and redundant)),
    }


def _flag(value: bool) -> str:
    return "true" if value else "false"


def summary_lines(result: RedundancyResult, config: RedundancyConfig) -> list[str]:
    """Return the run summary: totals, per split, top videos, event windows and apply."""
    rows = result.rows
    videos = {row["video_id"] for row in rows}
    lines = [f"redundancy: {len(rows)} kept frames in {len(videos)} videos, "
             + _counts(rows, frames=False)
             + f" (max_hamming {config.max_hamming}, max_mse {config.max_mse})"]
    per_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        per_split[row["split"]].append(row)
    for split in sorted(per_split):
        lines.append(f"split {split}: {_counts(per_split[split])}")
    redundant = Counter(row["video_id"] for row in rows if row["redundant"] == "true")
    totals = Counter(row["video_id"] for row in rows)
    top = sorted(totals, key=lambda v: (-redundant[v] / totals[v], v))[:TOP_VIDEOS]
    if top:
        lines.append(f"top {len(top)} videos by redundant share:")
        lines.extend(f"  {video}: {redundant[video]}/{totals[video]} "
                     f"({_pct(redundant[video], totals[video])})" for video in top)
    if result.windows is None:
        lines.append("event windows: none provided (no frames protected)")
    else:
        count = sum(len(spans) for spans in result.windows.values())
        lines.append(f"event windows: {count} windows on {len(result.windows)} videos, "
                     f"{result.protected} frames protected")
    if config.apply:
        lines.append("apply: on (redundant frames are not selected)")
    else:
        lines.append("apply: off (report-only: every frame stays selected for the next stages)")
    if result.failures:
        lines.append(f"failures: {len(result.failures)} unreadable frames")
    return lines


def _counts(rows: list[dict], frames: bool = True) -> str:
    """Return ``[N frames, ]G groups, R redundant (P%)`` for ``rows``."""
    groups = len({row["group_id"] for row in rows})
    redundant = sum(row["redundant"] == "true" for row in rows)
    head = f"{len(rows)} frames, " if frames else ""
    return f"{head}{groups} groups, {redundant} redundant ({_pct(redundant, len(rows))})"


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "0.0%"
