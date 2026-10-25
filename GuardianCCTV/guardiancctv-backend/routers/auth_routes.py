from fastapi import APIRouter, Depends, Request, Response, Cookie, HTTPException
from sqlalchemy.orm import Session
from core.database import get_db
from controllers import auth_controller
from dtos.auth_dto import LoginDTO
from core.rate_limit import limiter

# Ya no necesitas HTTPBearer ni Security
router = APIRouter(prefix="/api/auth", tags=["Authentication"])

@router.post("/login")
@limiter.limit("5/1minutes")
async def login(
    request: Request, 
    data: LoginDTO, 
    response: Response, # Añadimos Response aquí
    db: Session = Depends(get_db)
):
    # Pasamos el response al controlador
    return await auth_controller.login_controller(response, db, data)

@router.get("/refresh-token")
async def refresh_token(
    response: Response, 
    refresh_token: str = Cookie(None) # Leemos el token directamente de la cookie
):
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Refresh token no encontrado en las cookies")
        
    return await auth_controller.refresh_token_controller(response, refresh_token)

@router.post("/logout")
async def logout(
    response: Response, 
    access_token: str = Cookie(None) # Leemos el token directamente de la cookie
):
    if not access_token:
        raise HTTPException(status_code=401, detail="Access token no encontrado en las cookies")
        
    return await auth_controller.logout_controller(response, access_token)