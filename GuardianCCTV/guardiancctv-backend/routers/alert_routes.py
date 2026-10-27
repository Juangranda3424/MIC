from fastapi import APIRouter, Cookie, Depends, Query, WebSocket
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from controllers import alert_controller

router = APIRouter(tags=["Alerts"])

@router.get("/api/alerts")
async def get_alerts(
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None),  # Leemos el token directamente de la cookie
    limit: int = Query(100, ge=1, le=500, description="Cantidad máxima de alertas")
):
    return await alert_controller.get_alerts_controller(db, access_token, limit)

@router.websocket("/ws/alertas")
async def alerts_socket(
    websocket: WebSocket,
    token: str = Query(..., description="Token de autenticación JWT")
):
    await alert_controller.alerts_socket_controller(token, websocket)
