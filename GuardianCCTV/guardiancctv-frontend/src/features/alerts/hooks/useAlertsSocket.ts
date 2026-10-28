import { useEffect, useRef } from "react";
import axios from "axios";
import { ENDPOINTS } from "../../../config/constants";
import type { LiveAlert } from "../types";
import { useFreshToken } from "../../../hooks/useFreshToken";

const RECONNECT_DELAY_MS = 3000;

// Mantiene abierto el WebSocket global de alertas y llama a onAlert por cada mensaje.
// Cada (re)conexión pide un token vigente, porque el access token vence a los 15 minutos.
export const useAlertsSocket = (enabled: boolean, onAlert: (alert: LiveAlert) => void) => {
    // Guardamos el callback en un ref para no recrear el socket en cada render
    const onAlertRef = useRef(onAlert);
    const getFreshToken = useFreshToken();

    useEffect(() => {
        onAlertRef.current = onAlert;
    }, [onAlert]);

    useEffect(() => {
        if (!enabled) return;

        let ws: WebSocket | null = null;
        let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
        let active = true;

        const connect = async () => {
            let token: string;
            try {
                token = await getFreshToken();
            } catch (err) {
                // 401: la sesión venció y no se puede renovar, dejamos de reintentar.
                // Cualquier otro fallo (por ejemplo, backend caído) se reintenta.
                const status = axios.isAxiosError(err) ? err.response?.status : undefined;
                if (active && status !== 401) {
                    reconnectTimer = setTimeout(connect, RECONNECT_DELAY_MS);
                }
                return;
            }
            if (!active) return;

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
    }, [enabled, getFreshToken]);
};
