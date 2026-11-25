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

async def get_alert(db: AsyncSession, alert_id: int):
    return await db.get(Alert, alert_id)

async def get_alerts_by_ids(db: AsyncSession, alert_ids: list[int]):
    """Devuelve (id, estado, fecha) de las alertas que existen entre ``alert_ids``."""
    result = await db.execute(
        select(Alert.id, Alert.alert_status, Alert.timestamp).where(Alert.id.in_(alert_ids))
    )
    return result.all()

async def update_alert_status(db: AsyncSession, alert_id: int, alert_status: str, reviewer_user_id: int):
    """Cambia el estado y el revisor; devuelve (alerta, nombre de cámara, ubicación) o None."""
    result = await db.execute(
        select(Alert, Camera.camera_name, Camera.location)
        .join(Camera, Alert.camera_id == Camera.id)
        .where(Alert.id == alert_id)
    )
    row = result.first()
    if row is None:
        return None

    alert, camera_name, location = row
    alert.alert_status = alert_status
    alert.reviewer_user_id = reviewer_user_id
    await db.commit()
    await db.refresh(alert)
    return alert, camera_name, location

async def get_recent_alerts(db: AsyncSession, limit: int):
    """Devuelve (alerta, nombre de cámara, ubicación), de la más nueva a la más vieja."""
    result = await db.execute(
        select(Alert, Camera.camera_name, Camera.location)
        .join(Camera, Alert.camera_id == Camera.id)
        .order_by(Alert.timestamp.desc(), Alert.id.desc())
        .limit(limit)
    )
    return result.all()
