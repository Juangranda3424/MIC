import { Dialog } from "primereact/dialog";
import { Button } from "primereact/button";
import { InputText } from "primereact/inputtext";
import { Password } from "primereact/password";
import { Dropdown } from "primereact/dropdown";
import { InputSwitch } from "primereact/inputswitch";
import { useEffect, useRef } from "react";

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const DANGER = "var(--red-500, #ef4444)";
const SUCCESS = "var(--green-500, #22c55e)";

// Requisitos de la contraseña
const getPasswordRules = (password = "") => [
    { label: "Mínimo 12 caracteres", ok: password.length >= 12 },
    { label: "Una letra mayúscula", ok: /[A-Z]/.test(password) },
    { label: "Una letra minúscula", ok: /[a-z]/.test(password) },
    { label: "Un número", ok: /[0-9]/.test(password) },
    { label: "Un carácter especial (!@#$%&*...)", ok: /[^A-Za-z0-9\s]/.test(password) }
];

const styles = {
    dialog: { width: "36rem", maxWidth: "95vw", borderRadius: "16px", overflow: "hidden" },
    dialogHeader: { padding: "1.5rem 1.75rem", borderBottom: "1px solid var(--surface-border)", background: "linear-gradient(135deg, var(--primary-50, var(--surface-b)) 0%, var(--surface-card) 100%)" },
    dialogContent: { padding: "1.5rem 1.75rem" },
    dialogFooter: { padding: "1rem 1.75rem", borderTop: "1px solid var(--surface-border)", backgroundColor: "var(--surface-b)" },
    header: { display: "flex", alignItems: "center", gap: "1rem" },
    headerIcon: { display: "flex", alignItems: "center", justifyContent: "center", width: "3.25rem", height: "3.25rem", borderRadius: "14px", backgroundColor: "var(--primary-color)", color: "#fff", fontSize: "1.4rem", boxShadow: "0 6px 14px rgba(0, 0, 0, 0.18)" },
    headerTitle: { margin: 0, fontSize: "1.3rem", fontWeight: 800 },
    headerSubtitle: { margin: "0.2rem 0 0 0", fontSize: "0.85rem", color: "var(--text-color-secondary)" },
    form: { display: "flex", flexDirection: "column", gap: "1.5rem" },
    section: { display: "flex", flexDirection: "column", gap: "1rem" },
    sectionTitle: { display: "flex", alignItems: "center", gap: "0.5rem", margin: 0, paddingBottom: "0.5rem", borderBottom: "1px solid var(--surface-border)", fontSize: "0.8rem", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--primary-color)" },
    row: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(14rem, 1fr))", gap: "1rem" },
    field: { display: "flex", flexDirection: "column", gap: "0.4rem" },
    label: { fontWeight: 600, fontSize: "0.88rem" },
    required: { color: DANGER },
    inputWrapper: { position: "relative", display: "block" },
    inputIcon: { position: "absolute", top: "50%", left: "0.85rem", transform: "translateY(-50%)", color: "var(--text-color-secondary)", zIndex: 1 },
    input: { width: "100%", paddingLeft: "2.5rem" },
    fullWidth: { width: "100%" },
    error: { display: "flex", alignItems: "center", gap: "0.3rem", color: DANGER, fontSize: "0.8rem" },
    hint: { display: "flex", alignItems: "center", gap: "0.3rem", color: "var(--text-color-secondary)", fontSize: "0.8rem" },
    rulesBox: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(13rem, 1fr))", gap: "0.35rem 1rem", marginTop: "0.25rem", padding: "0.75rem 1rem", borderRadius: "10px", border: "1px solid var(--surface-border)", backgroundColor: "var(--surface-b)" },
    rule: { display: "flex", alignItems: "center", gap: "0.45rem", fontSize: "0.8rem" },
    roleItem: { display: "flex", alignItems: "center", gap: "0.6rem" },
    roleItemIcon: { color: "var(--primary-color)" },
    statusBox: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "1rem", padding: "0.85rem 1rem", borderRadius: "10px", border: "1px solid var(--surface-border)", backgroundColor: "var(--surface-b)" },
    statusText: { display: "flex", flexDirection: "column", gap: "0.15rem" },
    statusTitle: { fontWeight: 600, fontSize: "0.88rem" },
    statusDesc: { fontSize: "0.8rem", color: "var(--text-color-secondary)" },
    footer: { display: "flex", justifyContent: "flex-end", gap: "0.75rem" }
};

const emptyUser = { name: "", last_name: "", email: "", password: "", role_id: null, is_active: true };

const Field = ({ label, htmlFor, required, error, hint, children }) => (
    <div style={styles.field}>
        <label htmlFor={htmlFor} style={styles.label}>
            {label} {required && <span style={styles.required}>*</span>}
        </label>
        {children}
        {error ? (
            <small style={styles.error}>
                <i className="pi pi-exclamation-circle" /> {error}
            </small>
        ) : (
            hint && (
                <small style={styles.hint}>
                    <i className="pi pi-info-circle" /> {hint}
                </small>
            )
        )}
    </div>
);

const IconInput = ({ icon, invalid, ...props }) => (
    <span style={styles.inputWrapper}>
        <i className={icon} style={styles.inputIcon} />
        <InputText className={invalid ? "p-invalid" : ""} style={styles.input} {...props} />
    </span>
);

const SectionTitle = ({ icon, children }) => (
    <h3 style={styles.sectionTitle}>
        <i className={icon} /> {children}
    </h3>
);

const PasswordRules = ({ rules }) => (
    <div style={styles.rulesBox}>
        {rules.map((rule) => (
            <div key={rule.label} style={{ ...styles.rule, color: rule.ok ? SUCCESS : "var(--text-color-secondary)" }}>
                <i className={rule.ok ? "pi pi-check-circle" : "pi pi-circle"} />
                <span>{rule.label}</span>
            </div>
        ))}
    </div>
);

export const UserDialog = ({ visible, onHide, onSave, loading, user, setUser, roles = [], rolesLoading = false }) => {
    const current = user || emptyUser;
    const isEditing = Boolean(current.id);
    const isActive = current.is_active ?? true;

    const initialRef = useRef(null);
    
    // Se añade 'user' a las dependencias por si la data llega de forma asíncrona después de abrirse el modal
    useEffect(() => {
        if (visible) initialRef.current = { ...current };
    }, [visible, user]);

    const initial = initialRef.current;

    // Verificamos si la contraseña realmente fue modificada por el usuario (y no es el hash que viene de la base de datos)
    const isPasswordChanged = current.password && current.password !== initial?.password;

    const passwordRules = getPasswordRules(current.password ?? "");
    const passwordValid = passwordRules.every((rule) => rule.ok);
    const showPasswordRules = !isEditing || isPasswordChanged;

    const errors = {
        name: !current.name?.trim() ? "El nombre es obligatorio." : "",
        last_name: !current.last_name?.trim() ? "El apellido es obligatorio." : "",
        email: !current.email?.trim()
            ? "El correo es obligatorio."
            : !EMAIL_REGEX.test(current.email)
            ? "Escribe un correo válido."
            : "",
        password:
            !isEditing && !current.password
                ? "La contraseña es obligatoria."
                : isPasswordChanged && !passwordValid
                ? "La contraseña no cumple todos los requisitos."
                : "",
        role_id: !current.role_id ? "Selecciona un rol." : ""
    };

    const hasErrors = Object.values(errors).some(Boolean);

    // Ajustamos la detección de cambios para ignorar el password si sigue siendo el original
    const isDirty =
        ["name", "last_name", "email", "role_id", "is_active"].some(
            (field) => (current[field] ?? "") !== (initial?.[field] ?? "")
        ) || isPasswordChanged;

    const canSave = !hasErrors && (!isEditing || isDirty);

    const update = (field, value) => setUser({ ...current, [field]: value });

    const handleSave = () => {
        if (canSave) onSave();
    };

    // Cambio importante: Mostrar el error si el campo fue borrado accidentalmente (diferente al valor inicial) o si es nuevo pero ya fue tocado
    const err = (field) => {
        const valueChanged = (current[field] ?? "") !== (initial?.[field] ?? "");
        return (current[field] || valueChanged || isEditing) ? errors[field] : "";
    };

    const roleItemTemplate = (role) =>
        role ? (
            <div style={styles.roleItem}>
                <i className="pi pi-shield" style={styles.roleItemIcon} />
                <span>{role.name}</span>
            </div>
        ) : null;

    const dialogHeader = (
        <div style={styles.header}>
            <div style={styles.headerIcon}>
                <i className={isEditing ? "pi pi-user-edit" : "pi pi-user-plus"} />
            </div>
            <div>
                <h2 style={styles.headerTitle}>{isEditing ? "Editar usuario" : "Nuevo usuario"}</h2>
                <p style={styles.headerSubtitle}>
                    {isEditing ? "Modifica los datos de la cuenta." : "Completa los datos para crear la cuenta."}
                </p>
            </div>
        </div>
    );

    const dialogFooter = (
        <div style={styles.footer}>
            <Button label="Cancelar" icon="pi pi-times" outlined severity="secondary" onClick={onHide} />
            <Button
                label={isEditing ? "Actualizar" : "Guardar"}
                icon="pi pi-check"
                severity="success"
                loading={loading}
                disabled={!canSave}
                onClick={handleSave}
            />
        </div>
    );

    return (
        <Dialog
            visible={visible}
            onHide={onHide}
            header={dialogHeader}
            footer={dialogFooter}
            style={styles.dialog}
            headerStyle={styles.dialogHeader}
            contentStyle={styles.dialogContent}
            footerStyle={styles.dialogFooter}
            modal
            draggable={false}
            dismissableMask
        >
            <div style={styles.form}>
                <div style={styles.section}>
                    <SectionTitle icon="pi pi-id-card">Datos personales</SectionTitle>
                    <div style={styles.row}>
                        <Field label="Nombre" htmlFor="name" required error={err("name")}>
                            <IconInput
                                icon="pi pi-user"
                                id="name"
                                value={current.name ?? ""}
                                onChange={(e) => update("name", e.target.value)}
                                placeholder="Ej: María"
                                invalid={Boolean(err("name"))}
                                autoFocus
                            />
                        </Field>
                        <Field label="Apellido" htmlFor="last_name" required error={err("last_name")}>
                            <IconInput
                                icon="pi pi-user"
                                id="last_name"
                                value={current.last_name ?? ""}
                                onChange={(e) => update("last_name", e.target.value)}
                                placeholder="Ej: López"
                                invalid={Boolean(err("last_name"))}
                            />
                        </Field>
                    </div>
                </div>

                <div style={styles.section}>
                    <SectionTitle icon="pi pi-lock">Acceso a la cuenta</SectionTitle>

                    <Field label="Correo electrónico" htmlFor="email" required error={err("email")}>
                        <IconInput
                            icon="pi pi-envelope"
                            id="email"
                            type="email"
                            value={current.email ?? ""}
                            onChange={(e) => update("email", e.target.value)}
                            placeholder="correo@ejemplo.com"
                            invalid={Boolean(err("email"))}
                        />
                    </Field>

                    <Field
                        label="Contraseña"
                        htmlFor="password"
                        required={!isEditing}
                        error={err("password")}
                        hint={isEditing && !isPasswordChanged ? "Solo escríbela si quieres cambiarla." : ""}
                    >
                        <Password
                            inputId="password"
                            // Si estamos editando y no se ha modificado la contraseña, dejamos el campo visualmente vacío para no mostrar el hash
                            value={isEditing && !isPasswordChanged ? "" : (current.password ?? "")}
                            onChange={(e) => update("password", e.target.value)}
                            placeholder={isEditing ? "Déjala vacía para no cambiarla" : "Escribe una contraseña segura"}
                            toggleMask
                            feedback={false}
                            className={err("password") ? "p-invalid" : ""}
                            style={styles.fullWidth}
                            inputStyle={styles.fullWidth}
                        />
                        {showPasswordRules && <PasswordRules rules={passwordRules} />}
                    </Field>
                </div>

                <div style={styles.section}>
                    <SectionTitle icon="pi pi-shield">Permisos y estado</SectionTitle>

                    <Field label="Rol" htmlFor="role_id" required error={err("role_id")}>
                        <Dropdown
                            inputId="role_id"
                            value={current.role_id}
                            options={roles}
                            optionLabel="name"
                            optionValue="id"
                            onChange={(e) => update("role_id", e.value)}
                            itemTemplate={roleItemTemplate}
                            valueTemplate={(role) => (role ? roleItemTemplate(role) : <span>Selecciona un rol</span>)}
                            placeholder="Selecciona un rol"
                            emptyMessage="No hay roles disponibles"
                            loading={rolesLoading}
                            className={err("role_id") ? "p-invalid" : ""}
                            style={styles.fullWidth}
                        />
                    </Field>

                    <div style={styles.statusBox}>
                        <div style={styles.statusText}>
                            <label htmlFor="is_active" style={styles.statusTitle}>
                                Usuario {isActive ? "activo" : "inactivo"}
                            </label>
                            <span style={styles.statusDesc}>
                                {isActive
                                    ? "Puede iniciar sesión en el sistema."
                                    : "No podrá iniciar sesión hasta que lo actives."}
                            </span>
                        </div>
                        <InputSwitch
                            inputId="is_active"
                            checked={isActive}
                            onChange={(e) => update("is_active", e.value)}
                        />
                    </div>
                </div>
            </div>
        </Dialog>
    );
};