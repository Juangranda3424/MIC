import { Outlet, useNavigate } from "react-router-dom";
import { useLogout } from "../../features/auth/hooks/useLogout";
import { useAuth } from "../../features/auth/context/AuthProvider";
import { Menubar } from "primereact/menubar";
import { Button } from "primereact/button";
import { Avatar } from "primereact/avatar";
import { Toast } from "primereact/toast";
import { useToastMsg } from "../../utils/useToastMsg";
import { AlertsProvider } from "../../features/alerts/context/AlertsProvider";
import type { LiveAlert } from "../../features/alerts/types";
import { ROLES } from "../../config/constants";

const LIVE_ALERT_LIFE_MS = 10000;

export const MainLayout = () => {
    const navigate = useNavigate();

    const { auth } = useAuth();
    const { logout } = useLogout();
    const { toast, showError } = useToastMsg();

    // Aviso en vivo cada vez que llega una alerta por el WebSocket
    const handleLiveAlert = (alert: LiveAlert) => {
        const time = new Date(alert.timestamp).toLocaleTimeString();
        const confidence = Math.round(alert.confidence * 100);
        const weapon = alert.weapon.replace(/_/g, " ");
        showError(
            "Alerta: arma detectada",
            `${alert.camera_name} (${alert.location}) · ${weapon} · ${confidence}% · ${time}`,
            LIVE_ALERT_LIFE_MS
        );
    };

    // Datos del usuario
    const name = auth?.user?.name;
    const firstLetter = name ? name.charAt(0).toUpperCase() : "U";
    const roleId = auth?.user?.role_id;

    // Opciones del menú (sin `roles` = visible para todos)
    const allItems = [
        {
            label: 'Cámaras',
            icon: 'pi pi-video',
            command: () => navigate('/dashboard'),
        },
        {
            label: 'Historial de Alertas',
            icon: 'pi pi-clipboard',
            roles: [ROLES.ADMIN, ROLES.SUPERVISOR],
            command: () => navigate('/alerts'),
        },
        {
            label: 'Seguridad y Accesos',
            icon: 'pi pi-lock',
            roles: [ROLES.ADMIN],
            command: () => navigate('/security-access'),
        },
    ];

    // Nos quedamos solo con lo que el rol actual puede ver
    const items = allItems.filter(
        (item) => !item.roles || (roleId !== undefined && item.roles.includes(roleId))
    );

    // Gestiona el cierre de sesion
    const handleLogout = async () => {
        await logout();
    };

    // Header
    const header = (
        <div className="flex items-center justify-between ">
            <h1 className="m-05l font-extrabold">
                Guardian
                <span style={{ color: 'var(--primary-color)' }}>CCTV</span>
            </h1>
            <Button
                icon="pi pi-sign-out"
                severity="danger"
                iconPos="right"
                onClick={handleLogout}
            />
        </div>
    );

    // Lado izquierdo Navbar
    const start = (
        <div className="flex items-center">
            <Avatar
                label={firstLetter}
                className="m-05"
                style={{ backgroundColor: 'var(--primary-color)', color: 'var(--tertiary-color)' }}
            />
            <p className="m-05r">
                {name || "Cargando..."}
            </p>
        </div>
    );

    return (
        <div className="flex flex-col p-05">
            <Toast ref={toast} position="top-right" />

            {/* Barra de Navegación superior */}
            <div>
                {header}
                <Menubar
                    model={items}
                    start={start}
                />
            </div>

            {/* Contenedor principal donde se renderizan las páginas */}
            <div className="flex-1 w-full max-w-7xl mx-auto p-4 md:p-6">
                <AlertsProvider onAlert={handleLiveAlert}>
                    <Outlet />
                </AlertsProvider>
            </div>
        </div>
    );
};