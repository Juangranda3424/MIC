from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from models.alert import Alert
from models.camera import Camera


async def create_alert(db: AsyncSession, camera_id: int, critical_level: str):
    new_alert = Alert(camera_id=camera_id, critical_level=critical_level)
    db.add(new_alert)
    await db.commit()
    await db.refresh(new_alert)
    return new_alert

async def get_recent_alerts(db: AsyncSession, limit: int):
    """Devuelve (alerta, nombre de cámara, ubicación), de la más nueva a la más vieja."""
    result = await db.execute(
        select(Alert, Camera.camera_name, Camera.location)
        .join(Camera, Alert.camera_id == Camera.id)
        .order_by(Alert.timestamp.desc(), Alert.id.desc())
        .limit(limit)
    )
    return result.all()
