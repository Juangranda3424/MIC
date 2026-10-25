import { axiosPublic } from "../services/axios";
import { useAuth } from "../features/auth/context/AuthProvider";
import { jwtDecode } from "jwt-decode";

export const useRefreshToken = () => {
    const { setAuth } = useAuth();

    const refresh = async () => {
        const response = await axiosPublic.get("/api/auth/refresh-token", {
            withCredentials: true 
        });

        const newAccessToken = response.data.access_token;
        
        const decodedUser = jwtDecode(newAccessToken);

        setAuth(prev => {
            return { 
                ...prev, 
                accessToken: newAccessToken,
                user: decodedUser
            };
        });

        return newAccessToken;
    };

    return refresh;
};