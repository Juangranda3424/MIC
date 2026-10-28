import { axiosPublic } from "../services/axios";
import { useAuth } from "../features/auth/context/AuthProvider";
import { jwtDecode } from "jwt-decode";

// Shared across the whole app: concurrent callers wait for the same request,
// because the backend rotates the refresh token on every use.
let pendingRefresh: Promise<string> | null = null;

export const useRefreshToken = () => {
  const { setAuth } = useAuth();

  const requestNewToken = async () => {
    const response = await axiosPublic.get("/api/auth/refresh-token", {
      withCredentials: true,
    });

    const newAccessToken = response.data.access_token;
    setAuth((prev) => ({
      ...prev,
      accessToken: newAccessToken,
      user: jwtDecode(newAccessToken),
    }));
    return newAccessToken as string;
  };

  const refresh = () => {
    if (!pendingRefresh) {
      pendingRefresh = requestNewToken().finally(() => {
        pendingRefresh = null;
      });
    }
    return pendingRefresh;
  };

  return refresh;
};
