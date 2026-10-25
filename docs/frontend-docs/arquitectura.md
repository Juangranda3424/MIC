Arquitectura Modular por Capas (o Feature-Based / Clean Architecture en Frontend) usando React + Vite.

src/
├── assets/                  # Logos, íconos y archivos estáticos
├── components/              # Componentes UI reutilizables y genéricos
│   ├── ui/                  # Botones, Modales, Badges, Cards
│   └── layout/              # Header, Sidebar, Contenedor principal
├── config/                  # Variables de entorno y configuración de endpoints
│   └── constants.js         # URLs de WebSockets y API REST
├── features/                # MÓDULOS PRINCIPALES DE LA APP
│   ├── video-stream/        # Módulo de transmisión de video
│   │   ├── components/      # VideoPlayer, FrameOverlay, FpsCounter
│   │   ├── hooks/           # useVideoStream.js (Lógica de WebSocket)
│   │   └── services/        # Conexión binaria y decodificación
│   ├── alerts/              # Módulo de gestión de alertas
│   │   ├── components/      # AlertList, AlertItem, AlertFilter, AlertModal
│   │   ├── hooks/           # useAlertsStream.js, useAlertHistory.js
│   │   └── services/        # Fetch de API REST y WebSocket de eventos
│   ├── auth/                # Módulo de gestión de autenticación
│   │   ├── components/      # LoginForm, LogoutButton, AuthGuard
│   │   ├── hooks/           # useAuth.js, useTokenRefresh.js
│   │   └── services/        # API REST de login, refresh y logout
├── hooks/                   # Hooks globales reutilizables (ej. useWebSocket)
├── services/                # Cliente HTTP global (Axios o Fetch wrapper)
├── App.jsx                  # Integración de la vista principal
├── .env                     # Variables de entorno
├── main.jsx                 # Punto de entrada de React
└── index.css                # Estilos globales y Tailwind directives