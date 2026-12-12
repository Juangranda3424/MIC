# Project memory

## Product intent & audience

- **GuardianCCTV** (repo `Juangranda3424/MIC`): plataforma CCTV de detección de armas. Backend FastAPI con detector YOLO (armas de fuego y cuchillos) + modelo de pose (YOLOv8n-Pose) para determinar si un arma está empuñada; alertas en vivo por WebSocket con fotogramas de evidencia; revisión de alertas con retención de frames.
- Público objetivo: operadores de seguridad / administración con control de acceso por roles (JWT + RBAC).
- El usuario solicitó una landing page pública de alto impacto basada exclusivamente en la funcionalidad real del repo, sin romper rutas ni lógica existente.

## Brand personality & voice

- Tecnológico, sobrio, de precisión; tono profesional en español para la landing.
- Mensajería centrada en el valor real: "detección de armas con análisis de pose para saber si el arma está empuñada".

## Visual design & UX direction

- Modo oscuro de alto contraste: fondo `#050505`, tarjetas `#0F0F12` con `border-white/10`, tipografía blanca `#FFFFFF`, acentos sobrios (celeste/plata).
- Estética minimalista y elegante.
- Hero con escena 3D interactiva (@react-three/fiber + @react-three/drei): icosaedro metálico dentro de malla wireframe celeste con anillos de escaneo orbitales; reacciona al cursor, rota suavemente y se desplaza con el scroll.
- Animaciones con framer-motion.
- Navbar flotante que gana fondo al hacer scroll; botón "Entrar a la app".
- Secciones: Hero con CTA al dashboard, Bento Grid de 4 capacidades, arquitectura en 4 pasos (captura → detección → pose → alerta/revisión), footer minimalista con enlace al repo.

## Decisions, constraints & rationale

- Landing implementada en `src/features/landing/` del frontend.
- Rutas: `/` es la landing pública; el dashboard de cámaras se movió a `/dashboard`. Menú interno actualizado para que "Cámaras" apunte al dashboard. Login, alertas, seguridad y demás rutas intactas.
- Dependencias 3D/animación instaladas solo en la carpeta del frontend (React 19 sin conflictos de peer deps). Se revirtió una instalación accidental en la raíz del proyecto.
- Compilación de producción verificada sin errores; Vite dev no hace type-check.
- ~200 errores de tipos preexistentes en módulos (cámaras, seguridad, accesos) se dejaron intactos — no son del código nuevo.

## Open questions & assumptions

- Asumido que `/dashboard` es el destino correcto para el CTA principal desde la landing.
- Los errores de tipos preexistentes no se corrigieron; podría valer la pena abordarlos en el futuro.
- Póse / demo disponible: falta confirmar cómo se accede a la app en producción desde la landing.