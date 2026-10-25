from sqlalchemy.orm import Session
from repositories import user_repository
import bcrypt

async def get_all_users(db: Session, page: int = 1, limit: int = 10):
    return await user_repository.get_all_users(db, page, limit)

async def get_user_by_id(db: Session, user_id: int):
    return await user_repository.get_user_by_id(db, user_id)

async def get_user_by_email(db: Session, email: str):
    return await user_repository.get_user_by_email(db, email)

async def register_user(db: Session, name: str, last_name: str, email: str, hashed_password: str, role_id: int):
    return await user_repository.create_user(db, name, last_name, email, _hash_password(hashed_password), role_id)

async def update_user(db: Session, user_id: int, name: str = None, last_name: str = None, email: str = None, hashed_password: str = None, role_id: int = None, is_active: bool = None):
    if hashed_password is not None:
        hashed_password = _hash_password(hashed_password)
    return await user_repository.update_user(db, user_id, name, last_name, email, hashed_password, role_id, is_active)

def _hash_password(password: str) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")
