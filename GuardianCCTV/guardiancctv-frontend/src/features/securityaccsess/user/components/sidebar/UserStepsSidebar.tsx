import { Button } from "primereact/button";
import { Sidebar } from "primereact/sidebar";
import { Steps } from "primereact/steps";
import { useState } from "react";

const stepsInfo = [
    {
        icon: "pi pi-user",
        label: "Datos personales",
        info: "Haz clic en «Nuevo Usuario» e ingresa el nombre y el apellido de la persona."
    },
    {
        icon: "pi pi-envelope",
        label: "Credenciales",
        info: "Escribe un correo electrónico válido y único. Será el que use para iniciar sesión."
    },
    {
        icon: "pi pi-shield",
        label: "Rol",
        info: "Selecciona el rol (ID Rol) que tendrá el usuario. Esto define sus permisos en el sistema."
    },
    {
        icon: "pi pi-pencil",
        label: "Actualizar",
        info: "Para modificar un usuario existente, haz clic en el botón del lápiz en la columna de acciones de la tabla."
    },
    {
        icon: "pi pi-check",
        label: "Confirmar",
        info: "Revisa que los datos sean correctos y presiona «Guardar». El usuario aparecerá o se actualizará en la tabla."
    }
];

const styles = {
    sidebar: {
        width: "36rem",
        maxWidth: "100vw"
    },
    sidebarTitle: {
        margin: 0
    },
    sidebarSubtitle: {
        margin: "0 0 2.5rem 0",
        color: "var(--text-color-secondary)"
    },
    stepItem: {
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        cursor: "pointer",
        marginTop: "-25px"
    },
    stepCircle: {
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        width: "3rem",
        height: "3rem",
        borderRadius: "50%",
        border: "1px solid var(--primary-color)",
        zIndex: 1
    },
    stepIcon: {
        fontSize: "1.25rem"
    },
    stepLabel: {
        marginTop: "0.5rem",
        textAlign: "center"
    },
    infoBox: {
        marginTop: "2rem",
        padding: "1.25rem",
        borderRadius: "var(--border-radius)",
        border: "1px solid var(--surface-d)",
        backgroundColor: "var(--surface-b)"
    },
    infoTitle: {
        margin: "0 0 0.75rem 0",
        color: "var(--primary-color)"
    },
    infoText: {
        margin: 0,
        lineHeight: 1.6
    },
    footer: {
        display: "flex",
        justifyContent: "space-between",
        marginTop: "1.5rem"
    }
};

export const UserStepsSidebar = ({ visible, onHide }) => {
    const [activeIndex, setActiveIndex] = useState(0);

    const isLastStep = activeIndex === stepsInfo.length - 1;

    const itemRenderer = (item, itemIndex) => {
        const isActiveItem = activeIndex === itemIndex;

        return (
            <div style={styles.stepItem} onClick={() => setActiveIndex(itemIndex)}>
                <span
                    style={{
                        ...styles.stepCircle,
                        backgroundColor: isActiveItem ? "var(--primary-color)" : "var(--surface-b)",
                        color: isActiveItem ? "var(--surface-b)" : "var(--text-color-secondary)"
                    }}
                >
                    <i className={item.icon} style={styles.stepIcon} />
                </span>
                <small
                    style={{
                        ...styles.stepLabel,
                        color: isActiveItem ? "var(--primary-color)" : "var(--text-color-secondary)"
                    }}
                >
                    {item.label}
                </small>
            </div>
        );
    };

    const items = stepsInfo.map((step, index) => ({
        ...step,
        template: (item) => itemRenderer(item, index)
    }));

    const handleNext = () => {
        if (isLastStep) {
            onHide();
            setActiveIndex(0);
        } else {
            setActiveIndex(activeIndex + 1);
        }
    };

    return (
        <Sidebar
            visible={visible}
            position="right"
            onHide={onHide}
            style={styles.sidebar}
            header={<h2 style={styles.sidebarTitle}>¿Cómo ingresar o actualizar un usuario?</h2>}
        >
            <p style={styles.sidebarSubtitle}>
                Sigue estos pasos para registrar o editar un usuario en el sistema.
            </p>

            <Steps model={items} activeIndex={activeIndex} readOnly={false} />

            <div style={styles.infoBox}>
                <h3 style={styles.infoTitle}>
                    Paso {activeIndex + 1} de {stepsInfo.length}: {stepsInfo[activeIndex].label}
                </h3>
                <p style={styles.infoText}>{stepsInfo[activeIndex].info}</p>
            </div>

            <div style={styles.footer}>
                <Button
                    label="Anterior"
                    icon="pi pi-chevron-left"
                    text
                    disabled={activeIndex === 0}
                    onClick={() => setActiveIndex(activeIndex - 1)}
                />
                <Button
                    label={isLastStep ? "Entendido" : "Siguiente"}
                    icon={isLastStep ? "pi pi-check" : "pi pi-chevron-right"}
                    iconPos="right"
                    onClick={handleNext}
                />
            </div>
        </Sidebar>
    );
};