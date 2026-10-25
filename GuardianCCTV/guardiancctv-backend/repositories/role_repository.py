from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from models.rol import Role

async def get_all_roles(db: AsyncSession):
    result = await db.execute(select(Role))
    return result.scalars().all()


async def update_role(db: AsyncSession, role_id: int, name: str, description: str):
    result = await db.execute(select(Role).where(Role.id == role_id))
    role = result.scalar_one_or_none()
    if role:
        role.name = name
        role.description = description
        await db.commit()
        await db.refresh(role)
        return role
    return None