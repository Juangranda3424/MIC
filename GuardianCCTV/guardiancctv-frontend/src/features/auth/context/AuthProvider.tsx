import { createContext, useState, useContext, type ReactNode } from "react";

interface AuthState {
    accessToken?: string;
    user?: any; // Aquí puedes tipar los datos de tu usuario
}

interface AuthContextType {
    auth: AuthState;
    setAuth: React.Dispatch<React.SetStateAction<AuthState>>;
}

export const AuthContext = createContext<AuthContextType>({} as AuthContextType);

export const AuthProvider = ({ children }: { children: ReactNode }) => {
    const [auth, setAuth] = useState<AuthState>({});

    return (
        <AuthContext.Provider value={{ auth, setAuth }}>
            {children}
        </AuthContext.Provider>
    );
};

// Hook auxiliar para no tener que importar useContext y AuthContext en cada archivo
export const useAuth = () => {
    return useContext(AuthContext);
};