import { axiosPublic, axiosPrivate } from "../../../services/axios";

export const loginService = async (email: string, password: string) => {
    const response = await axiosPublic.post("/api/auth/login", {
        email,
        password
    });
    return response.data; 
};

export const logoutService = async () => {
    const response = await axiosPrivate.post("/api/auth/logout")
    return response.status;
}