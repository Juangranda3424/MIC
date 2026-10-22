"""Use case: build the calibration sample and fit flag thresholds from judged frames."""

from __future__ import annotations

from dataclasses import dataclass

from ..domain.calibration import (
    ABOVE, BELOW, DEFAULT_SPLITS, DEFECTS, ThresholdFit, apply_judgment, filter_splits,
    fit_threshold, metric_ranges, parse_judgment, stratified_sample,
)
from ..domain.errors import ExtractError
from ..domain.rules import FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED, KEPT

SAMPLE_COLUMNS = [
    "frame_id", "video_id", "split", "camera_id", "rel_path", "sharpness", "luma_mean",
    "saturated_pct", "judgment",
]
METRICS = ("sharpness", "luma_mean", "saturated_pct")

# flag -> (metric, rule direction, config key)
FLAG_RULES = {
    FLAG_BLURRY: ("sharpness", BELOW, "min_sharpness"),
    FLAG_DARK: ("luma_mean", BELOW, "min_luma"),
    FLAG_SATURATED: ("saturated_pct", ABOVE, "max_saturated_pct"),
}


@dataclass(frozen=True)
class FitReport:
    """Threshold fit per flag plus per-camera ranges of each metric on the judged sample."""

    fits: dict[str, ThresholdFit]
    ranges: dict[str, dict[str, tuple[int, float, float, float]]]
    frames: int


def build_sample(index_rows: list[dict], size: int, seed: int,
                 splits: tuple[str, ...] = DEFAULT_SPLITS) -> list[dict]:
    """Return ``size`` kept frames from ``splits``, stratified by camera, with an empty
    ``judgment``.

    Raises:
        ExtractError: ``size`` is out of range for the eligible frames.
    """
    kept = [row for row in filter_splits(index_rows, splits) if row["status"] == KEPT]
    sample = stratified_sample(kept, size, seed)
    return [{**{col: row[col] for col in SAMPLE_COLUMNS[:-1]}, "judgment": ""} for row in sample]


def review_frames(sample_rows: list[dict]) -> list[dict]:
    """Return ``{frame_id, judgment}`` per row in sample order (metrics left out on purpose
    so judging is not biased)."""
    return [{"frame_id": row["frame_id"], "judgment": row["judgment"] or ""}
            for row in sample_rows]


def set_judgment(sample_rows: list[dict], frame_id: object,
                 judgment: object) -> tuple[list[dict], str]:
    """Validate a judgment sent by the review page and apply it to a copy of the rows.

    Raises:
        ExtractError: Non-string fields, unknown frame or invalid judgment.
    """
    if not isinstance(frame_id, str) or not isinstance(judgment, str):
        raise ExtractError("frame_id and judgment must be strings")
    return apply_judgment(sample_rows, frame_id, judgment)


def fit_flags(sample_rows: list[dict]) -> FitReport:
    """Validate the judgments and fit one threshold per flag.

    Raises:
        ExtractError: Invalid judgments (all offending frame_ids listed) or
            non-numeric metrics.
    """
    defects, invalid = {}, []
    for row in sample_rows:
        try:
            defects[row["frame_id"]] = parse_judgment(row["judgment"] or "")
        except ExtractError:
            invalid.append(f"{row['frame_id']} ({row['judgment']!r})")
    if invalid:
        raise ExtractError(f"{len(invalid)} frames have an empty or invalid judgment "
                           f"(use good, or {'/'.join(DEFECTS)} joined with ';'): "
                           + ", ".join(invalid))
    values = {metric: [_number(row, metric) for row in sample_rows] for metric in METRICS}
    fits = {}
    for flag, (metric, direction, _key) in FLAG_RULES.items():
        positives = [flag in defects[row["frame_id"]] for row in sample_rows]
        fits[flag] = fit_threshold(values[metric], positives, direction)
    ranges = {metric: metric_ranges(sample_rows, metric) for metric in METRICS}
    return FitReport(fits, ranges, len(sample_rows))


def flag_thresholds(report: FitReport) -> dict[str, float | None]:
    """Return the ``flags`` config block proposed by ``report``."""
    return {key: report.fits[flag].threshold for flag, (_m, _d, key) in FLAG_RULES.items()}


def fit_lines(report: FitReport) -> list[str]:
    """Human-readable report: one block per flag plus per-camera metric ranges."""
    lines = [f"judged frames: {report.frames}"]
    for flag, (metric, direction, key) in FLAG_RULES.items():
        fit = report.fits[flag]
        rule = "<" if direction == BELOW else ">"
        lines.append(f"{flag} ({key}: flag when {metric} {rule} threshold)")
        if fit.threshold is None:
            lines.append(f"  threshold: null ({fit.reason}); positives {fit.positives}, "
                         f"negatives {fit.negatives}")
        else:
            lines.append(f"  threshold: {fit.threshold}; positives {fit.positives}, "
                         f"negatives {fit.negatives}; TP {fit.tp} FP {fit.fp} FN {fit.fn}; "
                         f"balanced accuracy {fit.balanced_accuracy}")
        for camera, (n, low, mid, high) in report.ranges[metric].items():
            lines.append(f"  {camera} {metric} (n={n}): min {low:g}, median {mid:g}, "
                         f"max {high:g}")
    return lines


def _number(row: dict, metric: str) -> float:
    """Return ``row[metric]`` as float or raise ExtractError naming the frame."""
    try:
        return float(row[metric])
    except (TypeError, ValueError):
        raise ExtractError(f"{row['frame_id']}: '{metric}' is not a number: "
                           f"{row[metric]!r}") from None
