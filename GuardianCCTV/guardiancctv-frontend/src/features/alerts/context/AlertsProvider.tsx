import { useCallback, useMemo, useRef, type ReactNode } from "react";
import { useAuth } from "../../auth/context/AuthProvider";
import { useAlertsSocket } from "../hooks/useAlertsSocket";
import { AlertsContext, type LiveAlertListener } from "./AlertsContext";
import type { LiveAlert } from "../types";

interface AlertsProviderProps {
    children: ReactNode;
    onAlert?: (alert: LiveAlert) => void;
}

// Abre un único socket de alertas y reparte cada alerta a los suscriptores
export const AlertsProvider = ({ children, onAlert }: AlertsProviderProps) => {
    const { auth } = useAuth();
    const listenersRef = useRef(new Set<LiveAlertListener>());

    const handleAlert = useCallback((alert: LiveAlert) => {
        onAlert?.(alert);
        listenersRef.current.forEach((listener) => listener(alert));
    }, [onAlert]);

    // Booleano y no el token: un refresh no debe cerrar y reabrir el socket
    useAlertsSocket(Boolean(auth?.accessToken), handleAlert);

    const value = useMemo(() => ({
        subscribe: (listener: LiveAlertListener) => {
            listenersRef.current.add(listener);
            return () => {
                listenersRef.current.delete(listener);
            };
        },
    }), []);

    return (
        <AlertsContext.Provider value={value}>
            {children}
        </AlertsContext.Provider>
    );
};
