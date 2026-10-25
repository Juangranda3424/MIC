from fastapi import HTTPException, WebSocket, status
from sqlalchemy.ext.asyncio import AsyncSession
from services import websocket_service, jwt_service

async def get_camera_stream_controller(db: AsyncSession, camera_id: int, token: str, websocket: WebSocket):
    """
    Controlador para autenticar e iniciar la transmisión de una cámara.
    """
    # Verificar token (ajusta según tu implementación exacta de jwt_service)
    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        # Llamar al servicio que maneja el bucle infinito del socket
        await websocket_service.stream_camera(websocket, camera_id, db)
    except Exception as e:
        print(f"Error en get_camera_stream_controller: {e}")
        # Los websockets cerrados abruptamente a veces generan errores internos, 
        # por lo que es mejor atraparlos aquí.