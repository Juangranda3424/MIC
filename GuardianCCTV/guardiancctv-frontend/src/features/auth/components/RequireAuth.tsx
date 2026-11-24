import { useLocation, Navigate, Outlet } from "react-router-dom";
import { useAuth } from "../context/AuthProvider";

interface RequireAuthProps {
    allowedRoles?: number[]; // ids de rol permitidos. Si no se pasa, basta con estar autenticado
}

export const RequireAuth = ({ allowedRoles }: RequireAuthProps) => {
    const { auth } = useAuth();
    const location = useLocation();

    // 1. Sin token -> al login
    if (!auth?.accessToken) {
        return <Navigate to="/login" state={{ from: location }} replace />;
    }

    // 2. La ruta exige roles y el usuario no tiene uno permitido
    if (allowedRoles && !allowedRoles.includes(auth.user?.role_id)) {
        return <Navigate to="/unauthorized" replace />;
    }

    // 3. Todo correcto
    return <Outlet />;
};