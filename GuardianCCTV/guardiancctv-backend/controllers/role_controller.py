from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from services import role_service, jwt_service

async def get_all_roles_controller(db: AsyncSession, token: str):

    payload, error = await jwt_service.verificar_token_administrador(db, token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        roles = await role_service.get_all_roles_service(db)
        return roles
    except Exception as e:
        print(f"Error en get_all_roles_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )

async def update_role_controller(db: AsyncSession, role_id: int, name: str, description: str, token: str):
    
    payload, error = await jwt_service.verificar_token_administrador(db, token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try:
        role = await role_service.update_role_service(db, role_id, name, description)
        if role is None:
            raise HTTPException(status_code=404, detail="Rol no encontrado")
        return role
    except Exception as e:
        print(f"Error en update_role_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno del servidor"
        )