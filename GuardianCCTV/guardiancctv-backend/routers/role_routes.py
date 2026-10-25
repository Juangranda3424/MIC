from fastapi import APIRouter, Depends, Cookie
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from controllers import role_controller
from dtos.role_dto import RoleDTO

router = APIRouter(prefix="/api/roles", tags=["Roles"])

@router.get("")
async def get_all_roles(
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None) 
):
    return await role_controller.get_all_roles_controller(db, access_token)

@router.put("/{role_id}")
async def update_role(
    role_id: int,
    role: RoleDTO,
    db: AsyncSession = Depends(get_db),
    access_token: str = Cookie(None)
):
    return await role_controller.update_role_controller(db, role_id, role.name, role.description, access_token)