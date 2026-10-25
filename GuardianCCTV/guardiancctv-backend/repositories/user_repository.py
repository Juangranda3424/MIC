from sqlalchemy import select, func, update, delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload
from models.user import User

async def get_all_users(db: AsyncSession, page: int = 1, limit: int = 10):
    offset = (page - 1) * limit

    # 1. Contar absolutamente todos los usuarios (sin filtro)
    count_stmt = select(func.count()).select_from(User)
    count_result = await db.execute(count_stmt)
    total_count = count_result.scalar() or 0

    # 2. Obtener usuarios (sin filtro)
    stmt = select(User).offset(offset).limit(limit)
    result = await db.execute(stmt)
    users = result.scalars().all()

    return {
        "data": [{
            "id": user.id,
            "name": user.name,
            "last_name": user.last_name,
            "email": user.email,
            "is_active": user.is_active,
            "role_id": user.role_id
        } for user in users],
        
        "total": total_count,
        "page": page,
        "limit": limit,
        "total_pages": (total_count + limit - 1) // limit
    }

async def get_user_by_id(db: AsyncSession, user_id: int):
    result = await db.execute(select(User).filter(User.id == user_id))
    return result.scalars().first()

async def get_user_by_email(db: AsyncSession, email: str):
    result = await db.execute(select(User).filter(User.email == email))
    return result.scalars().first()

async def create_user(db: AsyncSession, name: str, last_name: str, email: str, hashed_password: str, role_id: int ):
    new_user = User(name=name, last_name=last_name, email=email, hashed_password=hashed_password, is_active=True, role_id=role_id)
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    return new_user

async def update_user(db: AsyncSession, user_id: int, name: str = None, last_name: str = None, email: str = None, hashed_password: str = None, role_id: int = None, is_active: bool = None):
    result = await db.execute(select(User).filter(User.id == user_id))
    user = result.scalars().first()

    if not user:
        return None
    
    if is_active is not None:
        user.is_active = is_active
    if name is not None:
        user.name = name
    if last_name is not None:
        user.last_name = last_name
    if email is not None:
        user.email = email
    if hashed_password is not None:
        user.hashed_password = hashed_password
    if role_id is not None:
        user.role_id = role_id

    await db.commit()
    await db.refresh(user)
    return user

async def get_user_admin(db: AsyncSession, user_id: int):
    result = await db.execute(
        select(User).options(joinedload(User.role)).filter(User.id == user_id)
    )
    return result.scalars().first()