from fastapi import APIRouter, Query, WebSocket, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from controllers import websocket_controller

router = APIRouter(prefix="/ws/camera", tags=["Camera-Stream"])

@router.websocket("/{camera_id}")
async def get_camera_stream(
    camera_id: int,
    websocket: WebSocket,
    db: AsyncSession = Depends(get_db),
    token: str = Query(..., description="Token de autenticación JWT")
):
    await websocket_controller.get_camera_stream_controller(db, camera_id, token, websocket)