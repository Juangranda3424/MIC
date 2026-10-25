import { Outlet, useNavigate } from "react-router-dom";
import { useLogout } from "../../features/auth/hooks/useLogout";
import { useAuth } from "../../features/auth/context/AuthProvider";
import { Menubar } from "primereact/menubar";
import { Button } from "primereact/button";
import { Avatar } from "primereact/avatar";

export const MainLayout = () => {
    const navigate = useNavigate();

    const { auth } = useAuth();
    const { logout } = useLogout();

    // 1. Lo extraemos como una variable normal. 
    // Si aún no ha cargado, será undefined, pero React actualizará esto automáticamente cuando llegue.
    const name = auth?.user?.name;
    
    // 2. Calculamos la primera letra de forma segura
    const firstLetter = name ? name.charAt(0).toUpperCase() : "U";

    // Opciones del menú
    const items = [
        {
            label: 'Cámaras',
            icon: 'pi pi-video',
            command: () => navigate('/')
        },
        {
            label: 'Seguridad y Accesos',
            icon: 'pi pi-lock',
            command: () => navigate('/security-access')
        },
        {
            label: 'Historial de Alertas',
            icon: 'pi pi-clipboard',
            command: () => navigate('/alerts')
        },
    ];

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
            {/* Pasamos el texto (firstLetter) directamente, no una función */}
            <Avatar label={firstLetter} className="m-05" style={{ backgroundColor: 'var(--primary-color)', color: 'var(--tertiary-color)' }}/>
            
            {/* Si name no existe aún, mostramos "Cargando..." */}
            <p className="m-05r">
                {name || "Cargando..."}
            </p>
        </div>
    );

    return (
        <div className="flex flex-col p-05">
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
                <Outlet />
            </div>
        </div>
    );
};