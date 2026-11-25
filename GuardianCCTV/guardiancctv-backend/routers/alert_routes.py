from fastapi import APIRouter, Cookie, Depends, Path, Query, WebSocket
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from controllers import alert_controller
from dtos.alert_dto import AlertReviewDTO

router = APIRouter(tags=["Alerts"])

@router.get("/api/alerts")
async def get_alerts(
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None),  # Leemos el token directamente de la cookie
    limit: int = Query(100, ge=1, le=500, description="Cantidad máxima de alertas")
):
    return await alert_controller.get_alerts_controller(db, access_token, limit)

@router.patch("/api/alerts/{alert_id}")
async def review_alert(
    data: AlertReviewDTO,
    alert_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await alert_controller.review_alert_controller(db, access_token, alert_id, data)

@router.delete("/api/alerts/{alert_id}", status_code=204)
async def delete_alert(
    alert_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await alert_controller.delete_alert_controller(db, access_token, alert_id)

@router.get("/api/alerts/{alert_id}/frames/{index}")
async def get_alert_frame(
    alert_id: int = Path(..., ge=1),
    index: int = Path(..., ge=1, description="Número de fotograma, desde 1"),
    access_token: str = Cookie(None)
):
    return await alert_controller.get_alert_frame_controller(access_token, alert_id, index)

@router.websocket("/ws/alertas")
async def alerts_socket(
    websocket: WebSocket,
    token: str = Query(..., description="Token de autenticación JWT")
):
    await alert_controller.alerts_socket_controller(token, websocket)
