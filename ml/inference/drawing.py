"""Dibuja sobre un frame el resultado del pipeline armas + pose.

Colores:
    rojo     riesgo alto
    amarillo riesgo medio
    gris     riesgo bajo
    círculos verdes: muñecas visibles; el radio es la tolerancia de esa persona.
"""

from __future__ import annotations

import cv2

from ml.inference.weapon_pose import Assessment, Person, Risk, hand_tolerance

# Colores BGR por nivel de riesgo.
RISK_COLORS = {
    Risk.HIGH: (0, 0, 255),
    Risk.MEDIUM: (0, 255, 255),
    Risk.LOW: (160, 160, 160),
}
WRIST_COLOR = (0, 255, 0)

# Ancho para el que están pensados los grosores y el texto. En imágenes más
# grandes se escalan, para que sigan legibles al reducir la imagen.
BASE_WIDTH = 640


def _scale(frame) -> float:
    return max(1.0, frame.shape[1] / BASE_WIDTH)


def draw_people(frame, people: list[Person]) -> None:
    """Dibuja cada muñeca visible con un círculo del tamaño de su tolerancia."""
    scale = _scale(frame)
    for person in people:
        radius = int(hand_tolerance(person) or 0)
        for wrist in person.wrists():
            center = (int(wrist.x), int(wrist.y))
            cv2.circle(frame, center, round(4 * scale), WRIST_COLOR, -1)
            if radius > 0:
                cv2.circle(frame, center, radius, WRIST_COLOR, round(scale))


def draw_assessment(frame, assessment: Assessment, names: dict) -> None:
    """Dibuja la caja del arma con su nivel de riesgo y confianza ajustada."""
    scale = _scale(frame)
    w = assessment.weapon
    color = RISK_COLORS[assessment.risk]
    top_left, bottom_right = (int(w.x1), int(w.y1)), (int(w.x2), int(w.y2))
    cv2.rectangle(frame, top_left, bottom_right, color, round(2 * scale))
    label = (
        f"{names.get(w.cls, w.cls)} {assessment.risk.name} "
        f"{w.conf:.2f}->{assessment.confidence:.2f}{' held' if assessment.held else ''}"
    )
    cv2.putText(frame, label, (top_left[0], max(round(15 * scale), top_left[1] - round(6 * scale))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, color, round(scale), cv2.LINE_AA)
