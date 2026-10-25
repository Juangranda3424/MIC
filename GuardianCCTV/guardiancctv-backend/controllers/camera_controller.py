from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from services import camera_service, jwt_service

async def get_all_cameras_controller(db: AsyncSession, token: str):

    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        cameras = await camera_service.get_all_cameras_service(db)
        return cameras
    except Exception as e:
        print(f"Error en get_all_cameras_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )

async def insert_camera_controller(db: AsyncSession, camera_name: str, location: str, stream_url: str, status: str, user_id: int, token: str):

    payload, error = await jwt_service.verificar_token_administrador(db, token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        camera = await camera_service.insert_camera_service(db, camera_name, location, stream_url, status, user_id)
        return camera
    except Exception as e:
        print(f"Error en insert_camera_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )

async def update_camera_controller(db: AsyncSession, camera_id: int, camera_name: str, location: str, stream_url: str, status: str, token: str):
    payload, error = await jwt_service.verificar_token_administrador(db, token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        camera = await camera_service.update_camera_service(db, camera_id, camera_name, location, stream_url, status)
        if camera is None:
            raise HTTPException(status_code=404, detail="Cámara no encontrada")
        return camera
    except Exception as e:
        print(f"Error en update_camera_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )
