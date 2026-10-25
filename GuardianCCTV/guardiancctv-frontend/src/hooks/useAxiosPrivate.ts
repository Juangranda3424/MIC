import { useEffect } from "react";
import { axiosPrivate } from "../services/axios";
import { useRefreshToken } from "./useRefreshToken";

export const useAxiosPrivate = () => {
    const refresh = useRefreshToken();

    useEffect(() => {
        // Interceptar la RESPUESTA
        // Si falla por 401 (access token en cookie expirado), llamamos a refresh y reintentamos
        const responseIntercept = axiosPrivate.interceptors.response.use(
            (response) => response, 
            async (error) => {
                const prevRequest = error?.config;
                
                // Si el error es 401 y no hemos intentado reenviar la petición
                if (error?.response?.status === 401 && !prevRequest?.sent) {
                    prevRequest.sent = true;
                    
                    try {
                        // El hook refresh hará un GET/POST al backend.
                        // El backend responderá con un nuevo 'Set-Cookie' actualizando el Access Token.
                        await refresh();
                        
                        // Reintentamos la petición original.
                        // Al usar axiosPrivate, la nueva cookie se enviará automáticamente.
                        return axiosPrivate(prevRequest);
                    } catch (refreshError) {
                        return Promise.reject(refreshError);
                    }
                }
                return Promise.reject(error);
            }
        );

        // Limpieza del interceptor al desmontar
        return () => {
            axiosPrivate.interceptors.response.eject(responseIntercept);
        };
    }, [refresh]);

    return axiosPrivate;
};