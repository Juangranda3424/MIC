import { useCallback, useEffect, useRef } from "react";
import { jwtDecode } from "jwt-decode";
import { useAuth } from "../features/auth/context/AuthProvider";
import { useRefreshToken } from "./useRefreshToken";

// Refresh a bit early so the token does not expire during the handshake.
const EXPIRY_MARGIN_S = 30;

const isExpired = (token: string) => {
    const { exp } = jwtDecode<{ exp?: number }>(token);
    if (!exp) return true;
    return exp - EXPIRY_MARGIN_S <= Date.now() / 1000;
};

// Returns a stable function that resolves to a non-expired access token,
// refreshing it first when needed. WebSockets use it because they do not go
// through the axios 401 interceptor.
export const useFreshToken = () => {
    const { auth } = useAuth();
    const refresh = useRefreshToken();
    const tokenRef = useRef(auth.accessToken);
    const refreshRef = useRef(refresh);

    useEffect(() => {
        tokenRef.current = auth.accessToken;
        refreshRef.current = refresh;
    });

    return useCallback(async () => {
        const token = tokenRef.current;
        if (token && !isExpired(token)) return token;
        return refreshRef.current();
    }, []);
};
