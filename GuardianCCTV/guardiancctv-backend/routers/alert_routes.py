from fastapi import APIRouter, Query, WebSocket
from controllers import alert_controller

router = APIRouter(tags=["Alerts"])

@router.websocket("/ws/alertas")
async def alerts_socket(
    websocket: WebSocket,
    token: str = Query(..., description="Token de autenticación JWT")
):
    await alert_controller.alerts_socket_controller(token, websocket)
