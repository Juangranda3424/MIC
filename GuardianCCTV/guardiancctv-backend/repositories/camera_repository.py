from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from models.camera import Camera


async def get_all_cameras(db: AsyncSession):
    result = await db.execute(select(Camera))
    return result.scalars().all()

async def get_camera_by_id(db: AsyncSession, camera_id: int):
    result = await db.execute(select(Camera).where(Camera.id == camera_id))
    return result.scalar_one_or_none()

async def insert_camera(db: AsyncSession, camera_name: str, location: str, stream_url: str, status: str, user_id: int):
    new_camera = Camera(
        camera_name=camera_name,
        location=location,
        stream_url=stream_url,
        status=status,
        user_id=user_id
    )
    db.add(new_camera)
    await db.commit()
    await db.refresh(new_camera)
    return new_camera

async def update_camera(db: AsyncSession, camera_id: int, camera_name: str, location: str, stream_url: str, status: str):
    result = await db.execute(select(Camera).where(Camera.id == camera_id))
    camera = result.scalar_one_or_none()
    if camera:
        camera.camera_name = camera_name
        camera.location = location
        camera.stream_url = stream_url
        camera.status = status
        await db.commit()
        await db.refresh(camera)
        return camera
    return None