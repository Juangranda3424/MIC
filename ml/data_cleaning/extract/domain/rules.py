"""Domain: keep/discard decision and technical flags of one frame.

Key rule: flag, don't delete. Blurry, dark and saturated frames are kept
with a flag, because the model must stay robust to blur and low light and
the test set must contain those conditions. Only unusable frames (black,
frozen or corrupt) are discarded, and they still carry their flags for audit.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ExtractConfig
from .metrics import FrameMetrics

KEPT = "kept"
DISCARDED = "discarded"

REASON_BLACK = "black"
REASON_FROZEN = "frozen"
REASON_CORRUPT = "corrupt"

FLAG_BLURRY = "blurry"
FLAG_DARK = "dark"
FLAG_SATURATED = "saturated"


@dataclass(frozen=True)
class FrameDecision:
    """Outcome for one frame: status, discard reason (None when kept) and sorted flags."""

    status: str
    discard_reason: str | None
    flags: tuple[str, ...]


def classify(metrics: FrameMetrics, config: ExtractConfig) -> FrameDecision:
    """Decide whether a frame is kept or discarded and which flags it carries.

    Discard order: black (``luma_mean <= black_max_luma``) first, then frozen
    (``diff_prev <= frozen_max_diff``; the first frame is never frozen).
    """
    reason = _discard_reason(metrics, config)
    status = KEPT if reason is None else DISCARDED
    return FrameDecision(status, reason, _flags(metrics, config))


def corrupt_decision() -> FrameDecision:
    """Return the decision for a frame that could not be decoded."""
    return FrameDecision(DISCARDED, REASON_CORRUPT, ())


def _discard_reason(metrics: FrameMetrics, config: ExtractConfig) -> str | None:
    """Return the discard reason, or None when the frame is usable."""
    if metrics.luma_mean <= config.black_max_luma:
        return REASON_BLACK
    if metrics.diff_prev is not None and metrics.diff_prev <= config.frozen_max_diff:
        return REASON_FROZEN
    return None


def _flags(metrics: FrameMetrics, config: ExtractConfig) -> tuple[str, ...]:
    """Return the sorted flags; a flag with a None threshold is disabled."""
    flags = []
    if config.min_sharpness is not None and metrics.sharpness < config.min_sharpness:
        flags.append(FLAG_BLURRY)
    if config.min_luma is not None and metrics.luma_mean < config.min_luma:
        flags.append(FLAG_DARK)
    if config.max_saturated_pct is not None and metrics.saturated_pct > config.max_saturated_pct:
        flags.append(FLAG_SATURATED)
    return tuple(sorted(flags))
