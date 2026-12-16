import { axiosPrivate } from "../../../services/axios";
import type { Alert, AlertReviewStatus } from "../types";

// Obtener el historial de alertas (más recientes primero)
export const getAlertsService = async (limit = 100): Promise<Alert[]> => {
    const response = await axiosPrivate.get<Alert[]>("/api/alerts", { params: { limit } });
    return response.data;
};

// Marcar una alerta como confirmada o falsa alarma
export const reviewAlertService = async (id: number, alert_status: AlertReviewStatus): Promise<Alert> => {
    const response = await axiosPrivate.patch<Alert>(`/api/alerts/${id}`, { alert_status });
    return response.data;
};

// Borrar una alerta ya revisada (solo administrador)
export const deleteAlertService = async (id: number): Promise<void> => {
    await axiosPrivate.delete(`/api/alerts/${id}`);
};

// Obtener un fotograma de la alerta (index empieza en 1)
export const getAlertFrameService = async (id: number, index: number): Promise<Blob> => {
    const response = await axiosPrivate.get<Blob>(`/api/alerts/${id}/frames/${index}`, { responseType: "blob" });
    return response.data;
};
