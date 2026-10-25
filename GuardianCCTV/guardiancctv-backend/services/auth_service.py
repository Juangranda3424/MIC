from sqlalchemy.orm import Session
from repositories import user_repository
from services.jwt_service import generar_tokens
import bcrypt


async def login_user_service(db: Session, email: str, password: str):
    user = await user_repository.get_user_by_email(db, email)
    if user and _verify_password(password, user.hashed_password):
        return await generar_tokens(user.id, user.email, user.name, user.role_id)
    return None


def _verify_password(password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(
        password.encode("utf-8"),
        hashed_password.encode("utf-8")
    )