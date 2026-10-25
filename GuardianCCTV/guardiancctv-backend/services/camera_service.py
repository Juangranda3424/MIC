from sqlalchemy.orm import Session
from repositories import camera_repository

async def get_all_cameras_service(db: Session):
    return await camera_repository.get_all_cameras(db)

async def insert_camera_service(db: Session, camera_name: str, location: str, stream_url: str, status: str, user_id: int):
    return await camera_repository.insert_camera(db, camera_name, location, stream_url, status, user_id)

async def update_camera_service(db: Session, camera_id: int, camera_name: str, location: str, stream_url: str, status: str):
    return await camera_repository.update_camera(db, camera_id, camera_name, location, stream_url, status)

