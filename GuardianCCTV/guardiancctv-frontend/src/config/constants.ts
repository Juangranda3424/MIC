// URLs base desde el .env
export const API_BASE_URL: string = import.meta.env.VITE_API_BASE_URL;
console.log("MI URL BASE ES:", API_BASE_URL);
export const WS_BASE_URL: string = import.meta.env.VITE_WS_BASE_URL;

// Objeto de endpoints
export const ENDPOINTS = {

  // WebSocket global de alertas
  WS_ALERTAS: `${WS_BASE_URL}${import.meta.env.VITE_ENDPOINT_WS_ALERTAS}`,

  // Función para construir el WebSocket dinámico por cámara de PostgreSQL
  getWsVideoByCameraId: (camaraId: number | string): string => {
    const path = import.meta.env.VITE_ENDPOINT_WS_VIDEO || '/ws/video';
    return `${WS_BASE_URL}${path}/${camaraId}`;
  },
};

export const ROLES = {
  ADMIN: 1,
  SUPERVISOR: 2,
  GUARDIA: 3,
};