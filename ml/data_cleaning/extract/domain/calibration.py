"""Domain: flag-threshold calibration (stratified sample, judgment parsing, threshold fit).

The flag thresholds (blurry, dark, saturated) come from frames judged by
hand. A sample is drawn per camera in proportion to its frame count, because
Laplacian variance depends on resolution. Each threshold is the cut point on
its metric that best separates frames judged with that defect from the rest.
No I/O.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from .errors import ExtractError
from .rules import FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED

JUDGMENT_GOOD = "good"
DEFECTS = (FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED)

# Direction of a flag rule: BELOW flags ``value < threshold``, ABOVE flags ``value > threshold``.
BELOW = "below"
ABOVE = "above"


@dataclass(frozen=True)
class ThresholdFit:
    """Proposed threshold for one flag and how it scores on the judged frames.

    ``threshold`` is None when no cut can be proposed; ``reason`` says why.
    ``balanced_accuracy`` is the mean of the true positive and true negative rates.
    """

    threshold: float | None
    positives: int
    negatives: int
    tp: int = 0
    fp: int = 0
    fn: int = 0
    balanced_accuracy: float | None = None
    reason: str | None = None


def allocate(counts: dict[str, int], size: int) -> dict[str, int]:
    """Split ``size`` across strata in proportion to ``counts`` (largest remainder).

    Leftover units go to the largest fractional parts; ties go to the stratum
    that sorts first by name, so the result is deterministic.
    """
    total = sum(counts.values())
    exact = {key: size * count / total for key, count in counts.items()}
    result = {key: int(value) for key, value in exact.items()}
    leftover = size - sum(result.values())
    by_remainder = sorted(exact, key=lambda key: (-(exact[key] - result[key]), key))
    for key in by_remainder[:leftover]:
        result[key] += 1
    return result


def stratified_sample(rows: list[dict], size: int, seed: int,
                      key: str = "camera_id") -> list[dict]:
    """Draw ``size`` rows stratified by ``key``, reproducible for a given ``seed``.

    Rows are sorted by ``frame_id`` first, so the draw does not depend on the
    input order. The result is shuffled so strata are mixed while judging.

    Raises:
        ExtractError: ``size`` is < 1 or larger than the number of rows.
    """
    if not 1 <= size <= len(rows):
        raise ExtractError(f"sample size must be in 1..{len(rows)} (available frames), "
                           f"got {size}")
    strata: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["frame_id"]):
        strata[row[key]].append(row)
    quotas = allocate({name: len(group) for name, group in strata.items()}, size)
    rng = random.Random(seed)
    sample = []
    for name in sorted(strata):
        sample.extend(rng.sample(strata[name], quotas[name]))
    rng.shuffle(sample)
    return sample


def parse_judgment(text: str) -> frozenset[str]:
    """Parse one judgment cell into its set of defects (empty set for ``good``).

    Accepted: ``good`` alone, or one or more of ``blurry``, ``dark``,
    ``saturated`` joined with ``;`` (case-insensitive, trimmed, empty parts
    ignored).

    Raises:
        ExtractError: Empty, unknown, or ``good`` mixed with a defect.
    """
    parts = {part.strip().lower() for part in text.split(";")} - {""}
    if parts == {JUDGMENT_GOOD}:
        return frozenset()
    if not parts or not parts <= set(DEFECTS):
        raise ExtractError(f"invalid judgment {text!r}: use '{JUDGMENT_GOOD}' or "
                           f"{'/'.join(DEFECTS)} joined with ';'")
    return frozenset(parts)


def fit_threshold(values: list[float], positives: list[bool], direction: str) -> ThresholdFit:
    """Pick the cut point that best separates positives from negatives.

    Candidates are midpoints between consecutive distinct sorted values. The
    best candidate maximizes balanced accuracy; ties go to the more
    conservative cut, the one that flags fewer frames.

    Args:
        values: Metric value per judged frame.
        positives: True when the frame was judged with this defect.
        direction: ``BELOW`` (flag ``value < t``) or ``ABOVE`` (flag ``value > t``).
    """
    n_pos = sum(positives)
    n_neg = len(positives) - n_pos
    if n_pos == 0:
        return ThresholdFit(None, 0, n_neg, reason="no frame judged with this defect")
    if n_neg == 0:
        return ThresholdFit(None, n_pos, 0, reason="no frame judged without this defect")
    distinct = sorted(set(values))
    if len(distinct) < 2:
        return ThresholdFit(None, n_pos, n_neg, reason="metric has the same value on every frame")
    best = None
    for low, high in zip(distinct, distinct[1:]):
        cut = round((low + high) / 2, 4)
        if not low < cut < high:  # rounding collapsed onto a value: keep the exact midpoint
            cut = (low + high) / 2
        flagged = [v < cut if direction == BELOW else v > cut for v in values]
        tp = sum(f and p for f, p in zip(flagged, positives))
        fp = sum(f and not p for f, p in zip(flagged, positives))
        score = (tp / n_pos + (n_neg - fp) / n_neg) / 2
        rank = (score, -(tp + fp))
        if best is None or rank > best[0]:
            best = (rank, ThresholdFit(cut, n_pos, n_neg, tp, fp, n_pos - tp, round(score, 4)))
    return best[1]


def metric_ranges(rows: list[dict], metric: str,
                  key: str = "camera_id") -> dict[str, tuple[int, float, float, float]]:
    """Return ``{stratum: (n, min, median, max)}`` of ``metric`` per ``key``."""
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(float(row[metric]))
    return {name: (len(vals), min(vals), float(median(vals)), max(vals))
            for name, vals in sorted(groups.items())}
