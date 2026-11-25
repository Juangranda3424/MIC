import { useCallback, useEffect, useState } from "react";
import { getAlertsService } from "../services/alertService";
import { useLiveAlerts } from "../context/AlertsContext";
import type { Alert, LiveAlert } from "../types";

export const useAlerts = (limit = 100) => {
    const [alerts, setAlerts] = useState<Alert[]>([]);
    const [loading, setLoading] = useState(false);
    const { subscribe } = useLiveAlerts();

    // Obtener el historial de alertas
    const getAlerts = useCallback(async () => {
        setLoading(true);
        try {
            const data = await getAlertsService(limit);
            setAlerts(data);
        } catch (err) {
            console.error("Error al obtener las alertas:", err);
        } finally {
            setLoading(false);
        }
    }, [limit]);

    // Agrega al inicio una alerta en vivo (solo si se guardó y no está repetida)
    const prependAlert = useCallback((live: LiveAlert) => {
        if (live.id === null) return;
        const alert: Alert = {
            id: live.id,
            camera_id: live.camera_id,
            camera_name: live.camera_name,
            location: live.location,
            timestamp: live.timestamp,
            critical_level: live.critical_level,
            alert_status: live.alert_status,
            frame_count: live.frame_count,
        };
        setAlerts((prev) => (prev.some((a) => a.id === alert.id) ? prev : [alert, ...prev]));
    }, []);

    // Reemplaza una alerta de la lista (por ejemplo, después de revisarla)
    const replaceAlert = useCallback((updated: Alert) => {
        setAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
    }, []);

    // Quita una alerta borrada de la lista
    const removeAlert = useCallback((id: number) => {
        setAlerts((prev) => prev.filter((a) => a.id !== id));
    }, []);

    // Escuchamos las alertas en vivo mientras el hook esté montado
    useEffect(() => subscribe(prependAlert), [subscribe, prependAlert]);

    return {
        alerts,
        loading,
        getAlerts,
        prependAlert,
        replaceAlert,
        removeAlert,
    };
};
