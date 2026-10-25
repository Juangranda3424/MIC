import { useState } from "react";
import { InputText } from "primereact/inputtext";
import { Password } from "primereact/password";
import { Button } from "primereact/button";
import { Message } from "primereact/message";
import { useLogin } from "../hooks/useLogin";

export const FormLogin = () => {
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");

    const { login, loading } = useLogin();

    const authenticateUser = async () => {
        try {
            await login(email, password);
        } catch (err) {
            console.error("Error during login:", err);
        }
    }

    const header = (
        <div>
            <h1 className="m-05l font-extrabold font-align-center font-size">
                Guardian
            </h1>
            <h1 className="m-05l font-extrabold font-align-center font-size">
                <span style={{ color: 'var(--primary-color)' }}>CCTV</span>
            </h1>
        </div>
    );

    const footer = (
        <div className="flex justify-center m-05t">
            <Button label="Ingresar" icon="pi pi-sign-in" onClick={authenticateUser} loading={loading} />
        </div>
    );

    return (
        // Se agregó overflow: 'hidden' para que la ola no genere scroll innecesario
        <div style={{ display: 'flex', justifyContent: 'space-around', alignItems: 'center', height: '100vh', width: '100%', flexWrap: 'wrap', position: 'relative', overflow: 'hidden' }}>
            
            {header}
            
            <div className="flex flex-col items-center" style={{ zIndex: 1 }}>
                <i className="pi pi-unlock font-size font-extrabold" ></i>
                <h1 className="m-05l font-extrabold font-align-center">
                    Iniciar Sesión
                </h1>
                <div className="flex flex-col">
                    <InputText placeholder="Correo electrónico" value={email} onChange={(e) => setEmail(e.target.value)} className="m-05b"/>
                    <Password placeholder="Contraseña" value={password} onChange={(e) => setPassword(e.target.value)} toggleMask feedback={false} />
                    {loading && <Message severity="info" text="Autenticando..." />}
                </div>
                {footer}
            </div>

            {/* --- OLA (WAVE) EN EL FOOTER --- */}
            <svg 
                xmlns="http://www.w3.org/2000/svg" 
                viewBox="0 0 1440 320" 
                style={{ position: 'absolute', bottom: 0, left: 0, width: '100%', zIndex: 0 }}
            >
                <path 
                    fill="#000000" /* Aquí puedes poner 'var(--primary-color)' o el color oscuro que necesites */
                    fillOpacity="1" 
                    d="M0,128L48,144C96,160,192,192,288,186.7C384,181,480,139,576,144C672,149,768,203,864,224C960,245,1056,235,1152,197.3C1248,160,1344,96,1392,64L1440,32L1440,320L1392,320C1344,320,1248,320,1152,320C1056,320,960,320,864,320C768,320,672,320,576,320C480,320,384,320,288,320C192,320,96,320,48,320L0,320Z">
                </path>
            </svg>
            
        </div>
    );
};