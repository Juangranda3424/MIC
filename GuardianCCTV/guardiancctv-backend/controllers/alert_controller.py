from fastapi import HTTPException, WebSocket, WebSocketDisconnect, status
from sqlalchemy.ext.asyncio import AsyncSession
from services import alert_service, jwt_service

# Código de cierre WebSocket para credenciales inválidas (policy violation).
WS_POLICY_VIOLATION = 1008


async def alerts_socket_controller(token: str, websocket: WebSocket):
    """
    Controlador del WebSocket de alertas: autentica y mantiene la conexión abierta
    para recibir las alertas que envían los streams de las cámaras.
    """
    payload, error = await jwt_service.verificar_token(token, "access")
    if error:
        await websocket.close(code=WS_POLICY_VIOLATION)
        return

    await alert_service.manager.connect(websocket)
    try:
        # El cliente no envía nada; esperar mensajes solo detecta la desconexión.
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        alert_service.manager.disconnect(websocket)


async def get_alerts_controller(db: AsyncSession, token: str, limit: int):
    """Controlador del historial de alertas: devuelve las más recientes primero."""
    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        return await alert_service.list_alerts(db, limit)
    except Exception as e:
        print(f"Error en get_alerts_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )
