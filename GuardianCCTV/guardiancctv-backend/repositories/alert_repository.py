from sqlalchemy.ext.asyncio import AsyncSession
from models.alert import Alert


async def create_alert(db: AsyncSession, camera_id: int, critical_level: str):
    new_alert = Alert(camera_id=camera_id, critical_level=critical_level)
    db.add(new_alert)
    await db.commit()
    await db.refresh(new_alert)
    return new_alert
