mi_proyecto_fastapi/
│
├── app/
│   ├── routers/                  # Capa de presentación (Endpoints / Routers)
│   │
│   ├── core/                     # Configuración central y seguridad
│   │   ├── config.py             # Variables de entorno con pydantic-settings
│   │   ├── database.py           # Conexión a la BD (SQLAlchemy, Motor, Supabase, etc.)
│   │   └── security.py           # Funciones de hashing, JWT, etc.
│   │
│   ├── middlewares/                     # Operaciones de acceso a base de datos (Data Access Layer)
│   │   ├── crud_usuario.py
│   │   └── crud_item.py
│   │
│   ├── repositories/             # Repositorios para abstracción de la capa de datos
│   ├── controllers/              # Controladores
│   ├── models/                   # Modelos ORM (SQLAlchemy, Tortoise, etc.) o Esquemas de BD
│   │   ├── usuario_model.py
│   │   └── item_model.py
│   │
│   ├── schemas/                  # Esquemas Pydantic para validación de datos (DTOs)
│   │   ├── usuario_schema.py
│   │   └── item_schema.py
│   │
│   ├── services/                 # Lógica de negocio pesada / Servicios externos (ML, APIs de terceros)
│   │   ├── ml_service.py
│   │   └── payment_service.py
│   │
│   └── main.py                   # Punto de entrada de la aplicación FastAPI
│
├── tests/                        # Pruebas unitarias y de integración (pytest)
│   ├── conftest.py
│   └── test_api/
│
├── .env                          # Variables de entorno locales
├── .gitignore
├── Dockerfile                    # Despliegue en contenedores
├── docker-compose.yml
├── requirements.txt o pyproject.toml
└── README.md