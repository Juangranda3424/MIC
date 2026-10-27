import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from core.database import Base, engine
import routers
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Crear tablas
async def init_models():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

# Configurar el evento de arranque de FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se ejecuta antes de que el servidor empiece a recibir peticiones
    await init_models()
    yield

app = FastAPI(title="GuardianCCTV API", lifespan=lifespan)

# Configuración de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def inicio():
    return {"mensaje": "GuardianCCTV API funcionando"}


app.include_router(routers.role_routes.router)
app.include_router(routers.user_routes.router)
app.include_router(routers.auth_routes.router)
app.include_router(routers.camera_routes.router)
app.include_router(routers.websocket_routes.router)
app.include_router(routers.alert_routes.router)

# Evento que se ejecuta al iniciar la aplicación
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)