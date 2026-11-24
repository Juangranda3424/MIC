"""Política de retención de los fotogramas de alertas (protección de datos personales).

Los fotogramas se borran cuando superan los días de retención del estado de su
alerta, contados desde ``alerts.timestamp``. La alerta queda en el historial;
solo se borran sus imágenes. Las carpetas sin alerta en la base también se borran.

Variables de entorno (opcionales):
    ALERT_FRAMES_RETENTION_PENDING_DAYS      días para alertas pendientes (7)
    ALERT_FRAMES_RETENTION_CONFIRMED_DAYS    días para alertas confirmadas (30)
    ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS  días para falsas alarmas (0: se borran al marcarlas)
    ALERT_FRAMES_PURGE_INTERVAL_MINUTES      cada cuánto corre la limpieza (60)
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from repositories import alert_repository
from services import alert_frame_store

DEFAULT_RETENTION_DAYS = {"pending": 7, "confirmed": 30, "false_alarm": 0}
RETENTION_ENV = {
    "pending": "ALERT_FRAMES_RETENTION_PENDING_DAYS",
    "confirmed": "ALERT_FRAMES_RETENTION_CONFIRMED_DAYS",
    "false_alarm": "ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS",
}
DEFAULT_PURGE_INTERVAL_MINUTES = 60


def _env_int(name: str, default: int, minimum: int) -> int:
    """Entero de la variable ``name``; si falta o es inválida se usa ``default``."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(int(raw), minimum)
    except ValueError:
        print(f"Valor inválido en {name}={raw!r}; se usa {default}")
        return default


def retention_days() -> dict[str, int]:
    """Días de retención por estado de alerta."""
    return {status: _env_int(RETENTION_ENV[status], days, 0)
            for status, days in DEFAULT_RETENTION_DAYS.items()}


def purge_interval_seconds() -> int:
    """Segundos entre dos limpiezas."""
    return _env_int("ALERT_FRAMES_PURGE_INTERVAL_MINUTES", DEFAULT_PURGE_INTERVAL_MINUTES, 1) * 60


def days_for(status: str | None, policy: dict[str, int] | None = None) -> int:
    """Días de un estado; los desconocidos o nulos usan la retención de pendientes."""
    policy = policy or retention_days()
    return policy.get(status, policy["pending"])


def is_expired(status: str | None, timestamp: datetime | None, now: datetime, policy: dict[str, int]) -> bool:
    """True si los fotogramas de la alerta ya superaron su retención."""
    days = days_for(status, policy)
    if days == 0:
        return True
    if timestamp is None:
        return True  # sin fecha no se puede medir la retención: no se guarda para siempre
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return now - timestamp > timedelta(days=days)


async def purge_expired_frames(db, now: datetime | None = None, base: Path | None = None) -> list[int]:
    """Borra los fotogramas vencidos y los huérfanos; devuelve los ids borrados."""
    now = now or datetime.now(timezone.utc)
    folder_ids = await asyncio.to_thread(alert_frame_store.list_alert_ids, base)
    if not folder_ids:
        return []

    policy = retention_days()
    alerts = {alert_id: (status, timestamp)
              for alert_id, status, timestamp in await alert_repository.get_alerts_by_ids(db, folder_ids)}

    deleted = []
    for alert_id in folder_ids:
        alert = alerts.get(alert_id)
        if alert is not None and not is_expired(alert[0], alert[1], now, policy):
            continue
        try:
            await asyncio.to_thread(alert_frame_store.delete_frames, alert_id, base)
            deleted.append(alert_id)
        except OSError as e:
            print(f"Error al borrar los fotogramas de la alerta {alert_id}: {e}")
    return deleted


async def purge_loop(session_factory, interval_seconds: float):
    """Limpia al arrancar y luego cada ``interval_seconds``; un error no corta el ciclo."""
    while True:
        try:
            async with session_factory() as db:
                deleted = await purge_expired_frames(db)
            if deleted:
                print(f"Retención: fotogramas borrados de {len(deleted)} alertas")
        except Exception as e:
            print(f"Error en la limpieza de fotogramas de alertas: {e}")
        await asyncio.sleep(interval_seconds)
