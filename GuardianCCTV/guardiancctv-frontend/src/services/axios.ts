import axios from "axios";
import { API_BASE_URL } from "../config/constants.ts";

// Intancia de Axios para solicitudes públicas (sin autenticación)
export const axiosPublic = axios.create({
    baseURL: API_BASE_URL,
    headers: {
        "Content-Type": "application/json",
    },
    withCredentials: true
});

// Intancia de Axios para solicitudes privadas (con autenticación)
export const axiosPrivate = axios.create({
    baseURL: API_BASE_URL,
    headers: {
        "Content-Type": "application/json",
    },
    withCredentials: true, // Permite enviar cookies con las solicitudes
});