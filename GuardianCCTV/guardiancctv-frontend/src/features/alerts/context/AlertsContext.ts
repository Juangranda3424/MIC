import { createContext, useContext } from "react";
import type { LiveAlert } from "../types";

export type LiveAlertListener = (alert: LiveAlert) => void;

interface AlertsContextType {
    // Registra un listener para alertas en vivo; devuelve la función para darlo de baja
    subscribe: (listener: LiveAlertListener) => () => void;
}

export const AlertsContext = createContext<AlertsContextType>({
    subscribe: () => () => {},
});

export const useLiveAlerts = () => {
    return useContext(AlertsContext);
};
