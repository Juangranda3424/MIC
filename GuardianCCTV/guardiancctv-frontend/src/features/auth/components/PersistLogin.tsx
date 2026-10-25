import { useState, useEffect } from "react";
import { Outlet } from "react-router-dom";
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

    // Mientras intentamos recuperar la sesión, mostramos un loader
    // Una vez termine (con éxito o fracaso), renderizamos el contenido (Outlet)
    return (
        <>
            {isLoading ? <h1>Cargando sesión...</h1> : <Outlet />}
        </>
    );
};