"""Decide cuándo una racha de riesgo alto se convierte en una alerta.

Una alerta exige riesgo alto en varios frames analizados seguidos (un solo
frame suelto suele ser ruido del detector) y, después de disparar, respeta un
tiempo de espera para no registrar decenas de alertas del mismo evento.

Variables de entorno (opcionales):
    ALERT_MIN_FRAMES        frames seguidos con riesgo alto (3)
    ALERT_COOLDOWN_SECONDS  segundos entre alertas de la misma cámara (10)
"""

from __future__ import annotations

import os
import threading
import time

DEFAULT_MIN_FRAMES = 3
DEFAULT_COOLDOWN_SECONDS = 10.0


def load_trigger_settings(env=None) -> tuple[int, float]:
    """Devuelve (frames seguidos, segundos de espera) leídos del entorno."""
    env = os.environ if env is None else env
    min_frames = int(env.get("ALERT_MIN_FRAMES") or DEFAULT_MIN_FRAMES)
    cooldown = float(env.get("ALERT_COOLDOWN_SECONDS") or DEFAULT_COOLDOWN_SECONDS)
    return min_frames, cooldown


class AlertTrigger:
    """Cuenta frames seguidos con riesgo alto y aplica el tiempo de espera.

    Es seguro llamarlo desde varios hilos (por ejemplo, dos personas mirando
    la misma cámara comparten el mismo trigger).
    """

    def __init__(self, min_consecutive: int = DEFAULT_MIN_FRAMES,
                 cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS, clock=time.monotonic):
        self.min_consecutive = min_consecutive
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._streak = 0
        self._last_alert: float | None = None
        self._lock = threading.Lock()

    def update(self, high_risk: bool) -> bool:
        """Registra un frame analizado; devuelve True si hay que disparar una alerta."""
        with self._lock:
            if not high_risk:
                self._streak = 0
                return False

            self._streak += 1
            now = self.clock()
            in_cooldown = self._last_alert is not None and now - self._last_alert < self.cooldown_seconds
            if self._streak < self.min_consecutive or in_cooldown:
                return False

            self._last_alert = now
            self._streak = 0
            return True


_triggers: dict[int, AlertTrigger] = {}
_triggers_lock = threading.Lock()


def get_trigger(camera_id: int) -> AlertTrigger:
    """Devuelve el trigger de una cámara (uno solo por cámara, compartido entre streams)."""
    with _triggers_lock:
        if camera_id not in _triggers:
            min_frames, cooldown = load_trigger_settings()
            _triggers[camera_id] = AlertTrigger(min_frames, cooldown)
        return _triggers[camera_id]
