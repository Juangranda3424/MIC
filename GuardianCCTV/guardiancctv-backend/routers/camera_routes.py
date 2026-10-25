from fastapi import APIRouter, Depends, Cookie
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from controllers import camera_controller
from dtos.camera_dto import CameraDTO

router = APIRouter(prefix="/api/cameras", tags=["Cameras"])

@router.get("")
async def get_all_cameras(
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)  # Leemos el token directamente de la cookie
):
    return await camera_controller.get_all_cameras_controller(db, access_token)

@router.post("")
async def insert_camera(
    camera: CameraDTO,
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await camera_controller.insert_camera_controller(
        db, 
        camera.camera_name, 
        camera.location, 
        camera.stream_url, 
        camera.status, 
        camera.user_id, 
        access_token
    )

@router.put("/{camera_id}")
async def update_camera(
    camera_id: int,
    camera: CameraDTO,
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await camera_controller.update_camera_controller(
        db, 
        camera_id, 
        camera.camera_name, 
        camera.location, 
        camera.stream_url, 
        camera.status, 
        access_token
    )