"""Guarda las alertas de armas y las envía a los clientes conectados a /ws/alertas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fastapi import WebSocket
from sqlalchemy.ext.asyncio import AsyncSession
from repositories import alert_repository

HIGH_LEVEL = "High"
DEFAULT_STATUS = "pending"


@dataclass(frozen=True)
class AlertEvent:
    """Detección que disparó una alerta, generada en el hilo de la cámara."""

    camera_id: int
    weapon: str
    confidence: float
    detected_at: datetime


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


def build_payload(alert, camera, event: AlertEvent) -> dict:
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

    await connections.broadcast(build_payload(alert, camera, event))
