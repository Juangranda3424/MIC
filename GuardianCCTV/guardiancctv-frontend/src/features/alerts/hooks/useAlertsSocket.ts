import { useEffect, useRef } from "react";
import { ENDPOINTS } from "../../../config/constants";
import type { LiveAlert } from "../types";

const RECONNECT_DELAY_MS = 3000;

// Mantiene abierto el WebSocket global de alertas y llama a onAlert por cada mensaje
export const useAlertsSocket = (token: string | undefined, onAlert: (alert: LiveAlert) => void) => {
    // Guardamos el callback en un ref para no recrear el socket en cada render
    const onAlertRef = useRef(onAlert);

    useEffect(() => {
        onAlertRef.current = onAlert;
    }, [onAlert]);

    useEffect(() => {
        if (!token) return;

        let ws: WebSocket | null = null;
        let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
        let active = true;

        const connect = () => {
            ws = new WebSocket(`${ENDPOINTS.WS_ALERTAS}?token=${encodeURIComponent(token)}`);

            ws.onmessage = (event) => {
                try {
                    onAlertRef.current(JSON.parse(event.data) as LiveAlert);
                } catch (err) {
                    console.error("Mensaje de alerta inválido:", err);
                }
            };

            ws.onerror = (error) => {
                console.error("Error en WebSocket de alertas:", error);
            };

            ws.onclose = () => {
                // Si el cierre no fue nuestro, reintentamos tras una pequeña espera
                if (active) {
                    reconnectTimer = setTimeout(connect, RECONNECT_DELAY_MS);
                }
            };
        };

        connect();

        return () => {
            active = false;
            if (reconnectTimer) clearTimeout(reconnectTimer);
            ws?.close();
        };
    }, [token]);
};
