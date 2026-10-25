import { useLocation, Navigate, Outlet } from "react-router-dom";
import { useAuth } from "../context/AuthProvider";

export const RequireAuth = () => {
    const { auth } = useAuth();
    const location = useLocation();

    // Verificamos si existe un accessToken en nuestra memoria global
    if (auth?.accessToken) {
        // Outlet significa "Déjalo pasar a la ruta que estaba intentando ver"
        return <Outlet />;
    }

    // Si no hay token, lo redirigimos al login.
    // Guardamos la ruta a la que intentaba ir (state) para devolverlo ahí después de que inicie sesión.
    return <Navigate to="/login" state={{ from: location }} replace />;
};