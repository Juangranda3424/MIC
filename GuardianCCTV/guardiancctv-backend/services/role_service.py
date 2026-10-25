from sqlalchemy.orm import Session
from repositories import role_repository

async def get_all_roles_service(db: Session):
    return await role_repository.get_all_roles(db) 

async def update_role_service(db: Session, role_id: int, name: str, description: str):
    return await role_repository.update_role(db, role_id, name, description)