import { useRef } from "react";
import { Toast } from "primereact/toast";


export const useToastMsg = () => {
    const toast = useRef<Toast>(null);

    const showSuccess = (summary: string, detail: string, life = 3000) => {
        toast.current?.show({ severity: "success", summary, detail, life });
    };

    const showError = (summary: string, detail: string, life = 3000) => {
        toast.current?.show({ severity: "error", summary, detail, life });
    };

    const showWarn = (summary: string, detail: string, life = 3000) => {
        toast.current?.show({ severity: "warn", summary, detail, life });
    };

    const showInfo = (summary: string, detail: string, life = 3000) => {
        toast.current?.show({ severity: "info", summary, detail, life });
    };

    return {
        toast,
        showSuccess,
        showError,
        showWarn,
        showInfo
    };
};