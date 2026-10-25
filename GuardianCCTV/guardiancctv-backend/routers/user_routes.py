from fastapi import APIRouter, Depends, Query, Cookie
from sqlalchemy.orm import Session
from core.database import get_db
from controllers import user_controller
from dtos.auth_dto import RegisterDTO, UpdateUserDTO

router = APIRouter(prefix="/api/users", tags=["Users"])

@router.get("")
async def get_users(
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await user_controller.get_all_users_controller(db, page, limit, access_token)

@router.get("/{user_id}")
async def get_user_by_id(
    user_id: int,
    db: Session = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await user_controller.get_user_by_id_controller(db, user_id, access_token)

@router.post("")
async def register_user(
    data: RegisterDTO,
    db: Session = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await user_controller.register_user_controller(db, data.name, data.last_name, data.email, data.password, data.role_id, access_token)

@router.put("/{user_id}")
async def update_user(
    user_id: int,
    data: UpdateUserDTO,
    db: Session = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await user_controller.update_user_controller(
        db, user_id, data.name, data.last_name, data.email,
        data.password, access_token, data.role_id, data.is_active
    )