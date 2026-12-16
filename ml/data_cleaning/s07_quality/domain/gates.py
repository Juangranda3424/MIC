"""Domain: evaluate the configured gates against the metrics mapping.

A gate is ``pass`` when its rule holds; otherwise ``fail`` when it is
blocking and ``warn`` when it is a warning. The pipeline stops (exit 1) when
any blocking gate fails.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ...common.splits import KNOWN_SPLITS
from .config import BLOCKING, GateSpec, QualityConfig


@dataclass(frozen=True)
class GateResult:
    """Outcome of one gate: ``status`` is ``pass``, ``warn`` or ``fail``."""

    id: str
    description: str
    severity: str
    status: str
    detail: str

    def to_dict(self) -> dict:
        return {"id": self.id, "description": self.description, "severity": self.severity,
                "status": self.status, "detail": self.detail}


def _integrity(metrics: dict, params: dict) -> tuple[bool, str]:
    total = metrics["integrity"]["total_errors"]
    return total <= params["max_errors"], f"{total} errors (max {params['max_errors']})"


def _class_in_every_split(metrics: dict, params: dict) -> tuple[bool, str]:
    missing = []
    with_boxes = 0
    for name, data in metrics["sufficiency"].items():
        per_split = data["per_split"]
        if not sum(per_split[s]["instances"] for s in per_split):
            continue
        with_boxes += 1
        missing += [f"{name}/{s}" for s in KNOWN_SPLITS if not per_split[s]["instances"]]
    if not with_boxes:
        return False, "no class has boxes"
    return not missing, ("missing: " + ", ".join(missing)) if missing else \
        f"{with_boxes} class(es) with boxes in every split"


def _no_empty_split(metrics: dict, params: dict) -> tuple[bool, str]:
    empty = [s for s in KNOWN_SPLITS if not metrics["background_share"][s]["frames"]]
    return not empty, ("empty: " + ", ".join(empty)) if empty else "every split has frames"


def _background_share(metrics: dict, params: dict) -> tuple[bool, str]:
    shares = metrics["background_share"]
    outside = [f"{s} {shares[s]['pct']}%" for s in KNOWN_SPLITS if shares[s]["in_range"] is False]
    return not outside, ("outside range: " + ", ".join(outside)) if outside else "in range"


def _sufficiency(metrics: dict, params: dict) -> tuple[bool, str]:
    data = metrics["sufficiency"]
    if not data:
        return False, "no classes"
    gaps = [f"{name}: {d['gap_images']} images, {d['gap_instances']} instances short"
            for name, d in data.items() if d["gap_images"] or d["gap_instances"]]
    return not gaps, "; ".join(gaps) if gaps else "targets met"


def _tiny_boxes(metrics: dict, params: dict) -> tuple[bool, str]:
    pct = metrics["boxes"]["tiny"]["pct"]
    if pct is None:
        return True, "no boxes"
    return pct <= params["max_pct"], f"{pct}% tiny (max {params['max_pct']}%)"


def _flags_calibrated(metrics: dict, params: dict) -> tuple[bool, str]:
    state = metrics["process"]["flags"]["calibrated"]
    if state is None:
        return False, "extract config not given: calibration unknown"
    return bool(state), "calibrated" if state else "flags not calibrated (all thresholds null)"


def _anonymization(metrics: dict, params: dict) -> tuple[bool, str]:
    anon = metrics["process"]["anonymization"]
    return bool(anon["done"]), anon.get("note", "")


def _onp_weapon_overlap(metrics: dict, params: dict) -> tuple[bool, str]:
    overlap = metrics["onp_weapon_overlap"]
    if not overlap["applicable"]:
        return True, "not applicable: no objeto_no_peligroso boxes"
    splits = ", ".join(f"{s} {n}" for s, n in overlap["per_split"].items())
    return not overlap["pairs"], (f"{overlap['pairs']} pair(s) with IoU >= "
                                   f"{overlap['iou_threshold']} in {overlap['frames']} "
                                   f"frame(s): {splits}")


_RULES: dict[str, Callable[[dict, dict], tuple[bool, str]]] = {
    "integrity": _integrity,
    "class_in_every_split": _class_in_every_split,
    "no_empty_split": _no_empty_split,
    "background_share": _background_share,
    "sufficiency": _sufficiency,
    "tiny_boxes": _tiny_boxes,
    "flags_calibrated": _flags_calibrated,
    "anonymization": _anonymization,
    "onp_weapon_overlap": _onp_weapon_overlap,
}


def _evaluate(gate: GateSpec, metrics: dict) -> GateResult:
    ok, detail = _RULES[gate.id](metrics, gate.params)
    status = "pass" if ok else ("fail" if gate.severity == BLOCKING else "warn")
    return GateResult(gate.id, gate.description, gate.severity, status, detail)


def evaluate_gates(metrics: dict, config: QualityConfig) -> list[GateResult]:
    """Evaluate every configured gate in config order."""
    return [_evaluate(gate, metrics) for gate in config.gates]


def blocking_failed(results: list[GateResult]) -> bool:
    """True when any blocking gate failed."""
    return any(r.status == "fail" for r in results)


def gate_summary(results: list[GateResult]) -> dict:
    """Counts of gates: total, passed, warnings and blocking failures."""
    return {"total": len(results), "passed": sum(r.status == "pass" for r in results),
            "warnings": sum(r.status == "warn" for r in results),
            "blocking_failed": sum(r.status == "fail" for r in results)}
