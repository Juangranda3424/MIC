from fastapi import HTTPException, Response, WebSocket, WebSocketDisconnect, status
from sqlalchemy.ext.asyncio import AsyncSession
from dtos.alert_dto import AlertReviewDTO
from services import alert_frame_store, alert_service, jwt_service

# Código de cierre WebSocket para credenciales inválidas (policy violation).
WS_POLICY_VIOLATION = 1008

# Roles que pueden ver los fotogramas: administrador y supervisor.
FRAME_VIEWER_ROLES = (1, 2)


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


async def review_alert_controller(db: AsyncSession, token: str, alert_id: int, data: AlertReviewDTO):
    """Controlador de revisión: cambia el estado y registra al usuario que revisó."""
    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        alert = await alert_service.review_alert(db, alert_id, data.alert_status, int(payload["sub"]))
    except Exception as e:
        print(f"Error en review_alert_controller: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )

    if alert is None:
        raise HTTPException(status_code=404, detail="Alerta no encontrada")
    return alert


async def delete_alert_controller(db: AsyncSession, token: str, alert_id: int):
    """Controlador de borrado: solo administradores y solo alertas ya revisadas."""
    payload, error = await jwt_service.verificar_token_administrador(db, token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        result = await alert_service.delete_alert(db, alert_id)
    except Exception as e:
        print(f"Error en delete_alert_controller: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )

    if result == alert_service.NOT_FOUND:
        raise HTTPException(status_code=404, detail="Alerta no encontrada")
    if result == alert_service.PENDING:
        raise HTTPException(status_code=409, detail="No se puede borrar una alerta pendiente")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def get_alert_frame_controller(token: str, alert_id: int, index: int):
    """Controlador de fotogramas: devuelve el JPEG ``index`` de la alerta (solo administrador y supervisor)."""
    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)
    if payload.get("role_id") not in FRAME_VIEWER_ROLES:
        raise HTTPException(status_code=403, detail="No tiene permiso para ver los fotogramas")

    frame = alert_frame_store.read_frame(alert_id, index)
    if frame is None:
        raise HTTPException(status_code=404, detail="Fotograma no encontrado")
    return Response(content=frame, media_type="image/jpeg")
