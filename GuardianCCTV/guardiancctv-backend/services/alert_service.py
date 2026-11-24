"""Guarda las alertas de armas y las envía a los clientes conectados a /ws/alertas."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime

from fastapi import WebSocket
from sqlalchemy.ext.asyncio import AsyncSession
from repositories import alert_repository
from services import alert_frame_store, alert_retention

HIGH_LEVEL = "High"
DEFAULT_STATUS = "pending"

# Resultados de delete_alert
DELETED = "deleted"
PENDING = "pending"
NOT_FOUND = "not_found"

# Solo las alertas ya revisadas se pueden borrar
REVIEWED_STATUSES = ("confirmed", "false_alarm")
FALSE_ALARM = "false_alarm"


@dataclass(frozen=True)
class AlertEvent:
    """Detección que disparó una alerta, generada en el hilo de la cámara."""

    camera_id: int
    weapon: str
    confidence: float
    detected_at: datetime
    frames: tuple[bytes, ...] = ()  # JPEG anotados de la racha que disparó la alerta


class AlertConnectionManager:
    """Clientes conectados al WebSocket de alertas."""

    def __init__(self):
        self.connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.connections.discard(websocket)

    async def broadcast(self, payload: dict):
        """Envía el mensaje a todos; un cliente caído se descarta sin frenar al resto."""
        for websocket in list(self.connections):
            try:
                await websocket.send_json(payload)
            except Exception as e:
                print(f"Cliente de alertas descartado: {e}")
                self.disconnect(websocket)


manager = AlertConnectionManager()


def build_payload(alert, camera, event: AlertEvent, frame_count: int = 0) -> dict:
    """Mensaje que recibe el frontend; ``alert`` es None si no se pudo guardar."""
    timestamp = alert.timestamp if alert is not None and alert.timestamp else event.detected_at
    return {
        "id": alert.id if alert is not None else None,
        "camera_id": camera.id,
        "camera_name": camera.camera_name,
        "location": camera.location,
        "timestamp": timestamp.isoformat(),
        "critical_level": HIGH_LEVEL,
        "alert_status": alert.alert_status if alert is not None else DEFAULT_STATUS,
        "weapon": event.weapon,
        "confidence": round(event.confidence, 4),
        "frame_count": frame_count,
    }


async def raise_alert(db: AsyncSession, camera, event: AlertEvent,
                      connections: AlertConnectionManager = manager):
    """Guarda la alerta y la envía; si la base falla, igual avisa a los clientes."""
    alert = None
    try:
        alert = await alert_repository.create_alert(db, camera.id, HIGH_LEVEL)
    except Exception as e:
        print(f"Error al guardar la alerta de la cámara {camera.id}: {e}")
        await db.rollback()

    frame_count = 0
    if alert is not None and event.frames:
        try:
            await asyncio.to_thread(alert_frame_store.save_frames, alert.id, event.frames)
            frame_count = len(event.frames)
        except OSError as e:
            print(f"Error al guardar los fotogramas de la alerta {alert.id}: {e}")

    await connections.broadcast(build_payload(alert, camera, event, frame_count))


def alert_to_dict(alert, camera_name: str, location: str | None) -> dict:
    """Alerta guardada en el formato que usa el historial del frontend."""
    return {
        "id": alert.id,
        "camera_id": alert.camera_id,
        "camera_name": camera_name,
        "location": location,
        "timestamp": alert.timestamp.isoformat() if alert.timestamp else None,
        "critical_level": alert.critical_level,
        "alert_status": alert.alert_status,
        "frame_count": alert_frame_store.count_frames(alert.id),
    }


async def list_alerts(db: AsyncSession, limit: int) -> list[dict]:
    """Últimas ``limit`` alertas, de la más nueva a la más vieja."""
    rows = await alert_repository.get_recent_alerts(db, limit)
    return [alert_to_dict(alert, camera_name, location) for alert, camera_name, location in rows]


async def review_alert(db: AsyncSession, alert_id: int, alert_status: str, reviewer_id: int) -> dict | None:
    """Marca la alerta como revisada; None si no existe.

    Una falsa alarma con retención de 0 días pierde sus fotogramas en el acto.
    """
    row = await alert_repository.update_alert_status(db, alert_id, alert_status, reviewer_id)
    if row is None:
        return None
    alert, camera_name, location = row
    if alert_status == FALSE_ALARM and alert_retention.days_for(FALSE_ALARM) == 0:
        try:
            await asyncio.to_thread(alert_frame_store.delete_frames, alert.id)
        except OSError as e:
            print(f"Error al borrar los fotogramas de la alerta {alert.id}: {e}")
    return alert_to_dict(alert, camera_name, location)


async def delete_alert(db: AsyncSession, alert_id: int) -> str:
    """Borra una alerta ya revisada y sus fotogramas; las pendientes no se tocan."""
    alert = await alert_repository.get_alert(db, alert_id)
    if alert is None:
        return NOT_FOUND
    if alert.alert_status not in REVIEWED_STATUSES:
        return PENDING

    await db.delete(alert)
    await db.commit()
    # Los archivos se borran después del commit: si la BD falla, la alerta queda completa
    try:
        await asyncio.to_thread(alert_frame_store.delete_frames, alert_id)
    except OSError as e:
        print(f"Error al borrar los fotogramas de la alerta {alert_id}: {e}")
    return DELETED
