// Alerta guardada, tal como la devuelve GET /api/alerts
export interface Alert {
    id: number;
    camera_id: number;
    camera_name: string;
    location: string;
    timestamp: string;
    critical_level: string;
    alert_status: string;
}

// Alerta recibida en vivo por /ws/alertas (id es null si no se pudo guardar en la BD)
export interface LiveAlert extends Omit<Alert, "id"> {
    id: number | null;
    weapon: string;
    confidence: number;
}
