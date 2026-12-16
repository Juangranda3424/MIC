import { useState, useEffect } from "react";
import { Outlet } from "react-router-dom";
import { ProgressSpinner } from "primereact/progressspinner";
import { useAuth } from "../context/AuthProvider";
import { useRefreshToken } from "../../../hooks/useRefreshToken";

export const PersistLogin = () => {
    const [isLoading, setIsLoading] = useState(true);
    const { auth } = useAuth();
    const refresh = useRefreshToken();

    useEffect(() => {
        let isMounted = true;

        const verifyRefreshToken = async () => {
            try {
                // Va al backend con la cookie en silencio y trae un token fresco a la memoria
                await refresh();
            } catch (err) {
                console.error("La sesión expiró o no hay cookie válida");
            } finally {
                if (isMounted) setIsLoading(false);
            }
        };

        // Si recargamos la página y el estado global está vacío, intentamos recuperar la sesión
        if (!auth?.accessToken) {
            verifyRefreshToken();
        } else {
            setIsLoading(false);
        }

        return () => { isMounted = false; };
    }, [auth?.accessToken, refresh]);

    if (isLoading) {
        return (
            <div
                style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    height: "100vh",
                    width: "100%",
                }}
            >
                <ProgressSpinner
                    style={{ width: "120px", height: "120px" }}
                    strokeWidth="5"
                    animationDuration=".8s"
                    aria-label="Cargando sesión"
                />
            </div>
        );
    }

    return <Outlet />;
};