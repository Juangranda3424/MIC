"""Combina un detector de armas con un modelo de pose para estimar si el arma está siendo empuñada.

Este módulo contiene solo lógica pura (sin video ni dibujo), para que tanto los
scripts de prueba como el backend puedan reutilizarlo.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

# Índices de keypoints COCO que devuelve el modelo de pose.
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10

# Confianza mínima para considerar visible un keypoint. Por debajo de esto YOLO
# igual devuelve el punto (normalmente en (0, 0)), pero no es real.
DEFAULT_KEYPOINT_CONF = 0.5

# Tolerancia para decidir si una muñeca está "cerca" del arma, medida con el
# propio cuerpo para que se adapte a la distancia a la cámara.
# Valores iniciales sin validar: ajustarlos con datos de evaluación.
SHOULDER_TOLERANCE_FACTOR = 0.5  # fracción del ancho de hombros
HEIGHT_TOLERANCE_FACTOR = 0.1  # fracción del alto de la persona

# Ajuste de confianza y umbrales de riesgo (tomados de INV-02, sin validar).
HELD_BOOST = 1.30  # multiplica la confianza si el arma está empuñada
NOT_HELD_PENALTY = 0.40  # multiplica la confianza si nadie la sostiene
HIGH_RISK_THRESHOLD = 0.65  # riesgo alto: confianza mayor a esto y empuñada
MEDIUM_RISK_THRESHOLD = 0.40  # riesgo medio: confianza desde esto hasta el umbral alto


@dataclass(frozen=True)
class WeaponDetection:
    """Una caja de arma en píxeles (esquina superior izquierda x1, y1; inferior derecha x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int


@dataclass(frozen=True)
class Point:
    """Un punto en píxeles."""

    x: float
    y: float


@dataclass(frozen=True)
class Person:
    """Keypoints confiables de una persona; ``None`` si el punto no es visible.

    ``height`` es el alto en píxeles de la caja de la persona, si se conoce.
    """

    left_wrist: Point | None
    right_wrist: Point | None
    left_shoulder: Point | None = None
    right_shoulder: Point | None = None
    height: float | None = None

    def wrists(self) -> list[Point]:
        """Devuelve solo las muñecas visibles."""
        return [w for w in (self.left_wrist, self.right_wrist) if w is not None]


def _to_numpy(values) -> np.ndarray:
    """Acepta tensores de torch  o arrays de numpy ."""
    if hasattr(values, "cpu"):
        values = values.cpu().numpy()
    return np.asarray(values)


def extract_weapons(result) -> list[WeaponDetection]:
    """Lee las cajas de armas de un resultado de YOLO.

    Los modelos de detección normales llenan ``result.boxes``; los modelos de
    cajas orientadas (OBB) llenan ``result.obb``. Ambos exponen ``xyxy``,
    ``conf`` y ``cls``.
    """
    boxes = result.boxes if result.boxes is not None else result.obb
    if boxes is None:
        return []

    xyxy = _to_numpy(boxes.xyxy)
    conf = _to_numpy(boxes.conf)
    cls = _to_numpy(boxes.cls)

    return [
        WeaponDetection(
            x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
            conf=float(c), cls=int(k),
        )
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls)
    ]


def _visible_point(kpts: np.ndarray, idx: int, min_conf: float) -> Point | None:
    """Devuelve el keypoint ``idx`` si su confianza alcanza ``min_conf``."""
    x, y, conf = kpts[idx]
    if conf < min_conf:
        return None
    return Point(float(x), float(y))


def extract_people(result, min_conf: float = DEFAULT_KEYPOINT_CONF) -> list[Person]:
    """Lee las muñecas confiables de cada persona en un resultado de pose.

    ``result.keypoints.data`` tiene forma (personas, 17, 3), donde cada punto
    es (x, y, confianza).
    """
    if result.keypoints is None:
        return []

    data = _to_numpy(result.keypoints.data)

    # Alto de cada persona a partir de su caja (y2 - y1), si el resultado la trae.
    heights: list[float | None] = [None] * len(data)
    boxes = getattr(result, "boxes", None)
    if boxes is not None:
        xyxy = _to_numpy(boxes.xyxy)
        heights = [float(y2 - y1) for _, y1, _, y2 in xyxy]

    return [
        Person(
            left_wrist=_visible_point(kpts, LEFT_WRIST, min_conf),
            right_wrist=_visible_point(kpts, RIGHT_WRIST, min_conf),
            left_shoulder=_visible_point(kpts, LEFT_SHOULDER, min_conf),
            right_shoulder=_visible_point(kpts, RIGHT_SHOULDER, min_conf),
            height=height,
        )
        for kpts, height in zip(data, heights)
    ]


def _distance(a: Point, b: Point) -> float:
    """Distancia euclídea entre dos puntos."""
    return float(np.hypot(a.x - b.x, a.y - b.y))


def hand_tolerance(person: Person) -> float | None:
    """Distancia máxima (en píxeles) entre muñeca y arma para considerarla empuñada.

    Se calcula con dos referencias del cuerpo y se usa la mayor:
    - la mitad del ancho de hombros;
    - el 10 % del alto de la persona.
    Usar la mayor evita que una persona de perfil (hombros superpuestos)
    quede con tolerancia casi cero. Devuelve ``None`` sin ninguna referencia.
    """
    estimates = []
    if person.left_shoulder is not None and person.right_shoulder is not None:
        shoulder_width = _distance(person.left_shoulder, person.right_shoulder)
        estimates.append(SHOULDER_TOLERANCE_FACTOR * shoulder_width)
    if person.height is not None:
        estimates.append(HEIGHT_TOLERANCE_FACTOR * person.height)
    return max(estimates) if estimates else None


def distance_to_box(point: Point, weapon: WeaponDetection) -> float:
    """Distancia de un punto al borde más cercano de la caja del arma (0 si está adentro)."""
    # Si el punto está entre x1 y x2, los dos primeros términos son negativos y dx vale 0.
    dx = max(weapon.x1 - point.x, 0.0, point.x - weapon.x2)
    dy = max(weapon.y1 - point.y, 0.0, point.y - weapon.y2)
    return float(np.hypot(dx, dy))


def is_held(weapon: WeaponDetection, person: Person) -> bool:
    """Indica si alguna muñeca visible de la persona está sobre el arma o cerca de ella.

    Sin referencia para la tolerancia, solo cuenta una muñeca dentro de la caja.
    """
    tolerance = hand_tolerance(person) or 0.0
    return any(distance_to_box(wrist, weapon) <= tolerance for wrist in person.wrists())


class Risk(Enum):
    """Nivel de riesgo de una detección."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class Assessment:
    """Resultado de evaluar un arma contra las personas del frame."""

    weapon: WeaponDetection
    held: bool
    confidence: float
    risk: Risk


def adjusted_confidence(conf: float, held: bool) -> float:
    """Sube la confianza si el arma está empuñada y la baja si no (máximo 1)."""
    if held:
        return min(1.0, conf * HELD_BOOST)
    return conf * NOT_HELD_PENALTY


def risk_level(confidence: float, held: bool) -> Risk:
    """Clasifica el riesgo; el alto exige además que el arma esté empuñada."""
    if confidence > HIGH_RISK_THRESHOLD and held:
        return Risk.HIGH
    if MEDIUM_RISK_THRESHOLD <= confidence <= HIGH_RISK_THRESHOLD:
        return Risk.MEDIUM
    return Risk.LOW


def assess(weapon: WeaponDetection, people: list[Person]) -> Assessment:
    """Evalúa un arma: empuñada si alguna persona la sostiene."""
    held = any(is_held(weapon, person) for person in people)
    confidence = adjusted_confidence(weapon.conf, held)
    return Assessment(weapon, held, confidence, risk_level(confidence, held))
