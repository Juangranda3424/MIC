import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { jwtDecode } from "jwt-decode";
import { useAuth } from "../context/AuthProvider";
import { loginService } from "../services/authService";

export const useLogin = () => {
    const { setAuth } = useAuth(); 
    const navigate = useNavigate();

    const [error, setError] = useState("");
    const [loading, setLoading] = useState(false);

    const login = async (email: string, password: string) => {
        setLoading(true);
        setError("");

        try {
            const data = await loginService(email, password);

            // 2. Decodificamos el token para extraer los datos del usuario
            const decodedUser = jwtDecode(data.access_token);
            console.log(decodedUser)

            // 3. Guardamos el token intacto y los datos decodificados en el Contexto
            setAuth({ 
                accessToken: data.access_token, 
                user: decodedUser, // Ahora sí tienes los datos del usuario
            });

            navigate("/", { replace: true });

        } catch (err: any) {
            console.error("Error real:", err);
            if (!err?.response) {
                setError("El servidor no responde. Verifica tu conexión.");
            } else if (err.response?.status === 401 || err.response?.status === 422) {
                setError("Correo o contraseña incorrectos.");
            } else {
                setError("Ocurrió un error al intentar iniciar sesión.");
            }
        } finally {
            setLoading(false);
        }
    };

    return { login, loading, error };
};