from fastapi import HTTPException, status, Response, Cookie
from sqlalchemy.orm import Session
from services import auth_service, jwt_service


async def refresh_token_controller(response: Response, token: str):

    result, error = await jwt_service.validar_refresh_token(token)

    if error:
        raise HTTPException(status_code=401, detail=error)

    try: 
            
        access_token, refresh_token = result

        # Configuramos las nuevas cookies HttpOnly
        response.set_cookie(
            key="access_token",
            value=access_token,
            httponly=True,
            secure=False, # true si usas HTTPS en producción
            samesite="lax",
            max_age=900 # Tiempo en segundos (ej. 15 minutos)
        )

        response.set_cookie(
            key="refresh_token",
            value=refresh_token,
            httponly=True,
            secure=False, 
            samesite="lax",
            max_age=7 * 24 * 3600 # Tiempo en segundos (ej. 7 días)
        )

        return {
            "access_token": access_token
        }
    
    except Exception as e:
        print(f"Error en refresh_token_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del servidor"
        )


async def logout_controller(response: Response, token: str):
    
    payload, error = await jwt_service.verificar_token(token, "access")

    if error:
        raise HTTPException(status_code=401, detail=error)
    
    try: 
        jti = payload.get("jti")
        
        if jti:
            await jwt_service.delete_tokens(jti)

            # Eliminamos las cookies del navegador al hacer logout
            response.delete_cookie(key="access_token", httponly=True, samesite="lax")
            response.delete_cookie(key="refresh_token", httponly=True, samesite="lax")
            
            return {"message": "Sesión cerrada exitosamente"}
        else:
            raise HTTPException(status_code=400, detail="Token inválido o sin jti")
    except Exception as e:
        print(f"Error en logout_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del servidor"
        )



async def login_controller(response: Response, db: Session, login_data):

    result = await auth_service.login_user_service(db, login_data.email, login_data.password)
    
    if not result:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciales inválidas"
        )

    try: 
        
        access_token, refresh_token = result

        # Guardamos los tokens en cookies HttpOnly
        response.set_cookie(
            key="access_token",
            value=access_token,
            httponly=True,    # JavaScript no puede acceder a la cookie
            secure=False,      # Solo se envía por HTTPS
            samesite="lax",   # Protege contra CSRF
            max_age=900       # 15 minutos
        )

        response.set_cookie(
            key="refresh_token",
            value=refresh_token,
            httponly=True,
            secure=False,
            samesite="lax",
            max_age=7 * 24 * 3600 # 7 días
        )

        return {
            "access_token": access_token
        }
    
    except Exception as e:
        print(f"Error en login_controller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del servidor"
        )