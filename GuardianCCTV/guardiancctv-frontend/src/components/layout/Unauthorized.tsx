import { useNavigate } from "react-router-dom";
import { Button } from "primereact/button";


export const Unauthorized = () => {
    const navigate = useNavigate();

    return (
        <div
            style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                minHeight: "100vh",
                gap: "1rem",
                textAlign: "center",
                padding: "1rem",
            }}
        >
            <i
                className="pi pi-lock"
                style={{ fontSize: "5rem", color: "#ef4444" }}
            />
            <h1 style={{ margin: 0, fontSize: "2.5rem" }}>403 - Acceso denegado</h1>
            <p style={{ margin: 0, color: "#6b7280", maxWidth: "420px" }}>
                No tienes permisos para ver esta página. Si crees que es un error,
                contacta al administrador.
            </p>
            <div style={{ display: "flex", gap: "0.75rem", marginTop: "1rem" }}>
                <Button
                    label="Volver atrás"
                    icon="pi pi-arrow-left"
                    severity="secondary"
                    outlined
                    onClick={() => navigate(-1)}
                />
                <Button
                    label="Ir al inicio"
                    icon="pi pi-home"
                    onClick={() => navigate("/", { replace: true })}
                />
            </div>
        </div>
    );
};