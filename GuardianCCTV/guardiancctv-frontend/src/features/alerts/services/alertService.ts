import { axiosPrivate } from "../../../services/axios";
import type { Alert } from "../types";

// Obtener el historial de alertas (más recientes primero)
export const getAlertsService = async (limit = 100): Promise<Alert[]> => {
    const response = await axiosPrivate.get<Alert[]>("/api/alerts", { params: { limit } });
    return response.data;
};
