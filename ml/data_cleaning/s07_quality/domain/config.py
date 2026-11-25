"""Domain: the quality config model (metric settings and the team's gates)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .errors import QualityError

BLOCKING = "blocking"
WARNING = "warning"
SEVERITIES = (BLOCKING, WARNING)

# Gate id → allowed threshold keys with their defaults.
GATE_PARAMS: dict[str, dict] = {
    "integrity": {"max_errors": 0},
    "class_in_every_split": {},
    "no_empty_split": {},
    "background_share": {},
    "sufficiency": {},
    "tiny_boxes": {"max_pct": 20.0},
    "flags_calibrated": {},
    "anonymization": {},
    "onp_weapon_overlap": {},
}
GATE_IDS = tuple(GATE_PARAMS)

_DEFAULT_GATES = (
    ("integrity", BLOCKING, "No integrity errors (missing or unreadable files, bad boxes, "
                            "unlabeled frames, label rows out of sync, split mismatches)."),
    ("class_in_every_split", BLOCKING, "Every class with boxes has boxes in train, val and test."),
    ("no_empty_split", BLOCKING, "Train, val and test each hold at least one frame."),
    ("background_share", WARNING, "Background frames (empty + negative) per split inside the "
                                  "target range."),
    ("sufficiency", WARNING, "Train reaches the per-class image and instance targets "
                             "(Ultralytics guidance)."),
    ("tiny_boxes", WARNING, "Share of tiny boxes at the training size under the limit."),
    ("flags_calibrated", WARNING, "Extract flag thresholds are calibrated (not null)."),
    ("anonymization", WARNING, "Faces are anonymized (stage 3)."),
    ("onp_weapon_overlap", WARNING, "No objeto_no_peligroso box overlaps a weapon box of the "
                                    "same frame at or above the IoU threshold."),
)
_SECTIONS = {
    "sufficiency": ("min_images_per_class", "min_instances_per_class"),
    "background_share": ("min_pct", "max_pct"),
    "tiny_box": ("min_side_px", "imgsz", "max_relative_area"),
    "edge_density": ("gradient_threshold", "max_side"),
    "onp_overlap": ("iou_threshold",),
}


@dataclass(frozen=True)
class GateSpec:
    """One gate: ``id`` (a key of ``GATE_PARAMS``), text, severity and thresholds."""

    id: str
    description: str
    severity: str
    params: dict = field(default_factory=dict)


def _default_gates() -> tuple[GateSpec, ...]:
    return tuple(GateSpec(gate_id, text, severity, dict(GATE_PARAMS[gate_id]))
                 for gate_id, severity, text in _DEFAULT_GATES)


@dataclass(frozen=True)
class QualityConfig:
    """Settings of the quality stage.

    Sufficiency targets follow Ultralytics guidance (>= 1500 images and >= 10000
    instances per class). Tiny boxes: shortest side under ``tiny_min_side_px``
    after letterboxing the frame to ``tiny_imgsz`` (None = frame pixels), or a
    relative area under ``tiny_max_relative_area`` when set. Edge density
    counts pixels whose gradient magnitude exceeds ``edge_gradient_threshold``
    (0..255 gray) on the frame downscaled to ``edge_max_side``. An ONP box and a
    weapon box of the same frame overlap when their IoU is >= ``onp_overlap_iou``.
    """

    min_images_per_class: int = 1500
    min_instances_per_class: int = 10000
    background_min_pct: float = 0.0
    background_max_pct: float = 10.0
    tiny_min_side_px: int = 32
    tiny_imgsz: int | None = 640
    tiny_max_relative_area: float | None = None
    edge_gradient_threshold: float = 40.0
    edge_max_side: int = 320
    onp_overlap_iou: float = 0.5
    gates: tuple[GateSpec, ...] = field(default_factory=_default_gates)

    @classmethod
    def from_dict(cls, data: Mapping) -> QualityConfig:
        """Build and validate a config from its JSON-like mapping (missing keys: defaults).

        Raises:
            QualityError: Not an object, unknown keys, wrong types or out-of-range values.
        """
        if not isinstance(data, Mapping):
            raise QualityError(f"config must be a JSON object, got {data!r}")
        _no_unknown(data, (*_SECTIONS, "gates"), "config")
        sections = {}
        for name, keys in _SECTIONS.items():
            section = data.get(name, {})
            if not isinstance(section, Mapping):
                raise QualityError(f"config: '{name}' must be an object")
            _no_unknown(section, keys, f"config '{name}'")
            sections[name] = section
        suff, back = sections["sufficiency"], sections["background_share"]
        tiny, edge = sections["tiny_box"], sections["edge_density"]
        values = {
            "min_images_per_class": _int(suff, "min_images_per_class", 1500, 0),
            "min_instances_per_class": _int(suff, "min_instances_per_class", 10000, 0),
            "background_min_pct": _num(back, "min_pct", 0.0, 0.0, 100.0),
            "background_max_pct": _num(back, "max_pct", 10.0, 0.0, 100.0),
            "tiny_min_side_px": _int(tiny, "min_side_px", 32, 1),
            "tiny_imgsz": _int(tiny, "imgsz", 640, 32, nullable=True),
            "tiny_max_relative_area": _num(tiny, "max_relative_area", None, 0.0, 1.0,
                                           nullable=True),
            "edge_gradient_threshold": _num(edge, "gradient_threshold", 40.0, 0.0, 1000.0),
            "edge_max_side": _int(edge, "max_side", 320, 16),
            "onp_overlap_iou": _fraction(sections["onp_overlap"], "iou_threshold", 0.5),
        }
        if values["background_min_pct"] > values["background_max_pct"]:
            raise QualityError("config 'background_share': min_pct must be <= max_pct")
        if "gates" in data:
            values["gates"] = _gates(data["gates"])
        return cls(**values)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        return {
            "sufficiency": {"min_images_per_class": self.min_images_per_class,
                            "min_instances_per_class": self.min_instances_per_class},
            "background_share": {"min_pct": self.background_min_pct,
                                 "max_pct": self.background_max_pct},
            "tiny_box": {"min_side_px": self.tiny_min_side_px, "imgsz": self.tiny_imgsz,
                         "max_relative_area": self.tiny_max_relative_area},
            "edge_density": {"gradient_threshold": self.edge_gradient_threshold,
                             "max_side": self.edge_max_side},
            "onp_overlap": {"iou_threshold": self.onp_overlap_iou},
            "gates": [{"id": g.id, "description": g.description, "severity": g.severity,
                       **g.params} for g in self.gates],
        }


def _gates(raw) -> tuple[GateSpec, ...]:
    """Validate the gate list: known unique ids, text, severity and known thresholds."""
    if not isinstance(raw, list):
        raise QualityError("config: 'gates' must be a list")
    gates, seen = [], set()
    for item in raw:
        if not isinstance(item, Mapping):
            raise QualityError(f"config: gate must be an object, got {item!r}")
        gate_id = item.get("id")
        if gate_id not in GATE_PARAMS:
            raise QualityError(f"config: unknown gate id {gate_id!r}, allowed {list(GATE_IDS)}")
        if gate_id in seen:
            raise QualityError(f"config: gate {gate_id!r} listed twice")
        seen.add(gate_id)
        allowed = GATE_PARAMS[gate_id]
        _no_unknown(item, ("id", "description", "severity", *allowed), f"gate {gate_id!r}")
        text = item.get("description")
        if not isinstance(text, str) or not text.strip():
            raise QualityError(f"gate {gate_id!r}: 'description' must be a non-empty string")
        if item.get("severity") not in SEVERITIES:
            raise QualityError(f"gate {gate_id!r}: 'severity' must be one of {list(SEVERITIES)}")
        params = {}
        if "max_errors" in allowed:
            params["max_errors"] = _int(item, "max_errors", allowed["max_errors"], 0)
        if "max_pct" in allowed:
            params["max_pct"] = _num(item, "max_pct", allowed["max_pct"], 0.0, 100.0)
        gates.append(GateSpec(gate_id, text, item["severity"], params))
    return tuple(gates)


def _no_unknown(data: Mapping, allowed, where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise QualityError(f"{where}: unknown keys {unknown}, allowed {list(allowed)}")


def _int(data: Mapping, key: str, default, low: int, nullable: bool = False):
    """Return ``data[key]`` as an int >= ``low`` (booleans and floats rejected)."""
    value = data.get(key, default)
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise QualityError(f"config: '{key}' must be an integer >= {low}, got {value!r}")
    return value


def _fraction(data: Mapping, key: str, default: float) -> float:
    """Return ``data[key]`` as a float in ``(0, 1]`` (booleans rejected)."""
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise QualityError(f"config: '{key}' must be a number in (0, 1], got {value!r}")
    return float(value)


def _num(data: Mapping, key: str, default, low: float, high: float, nullable: bool = False):
    """Return ``data[key]`` as a float in ``low..high`` (booleans rejected)."""
    value = data.get(key, default)
    if value is None and nullable:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not low <= value <= high):
        raise QualityError(f"config: '{key}' must be a number in {low}..{high}, got {value!r}")
    return float(value)
