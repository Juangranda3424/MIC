import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { logoutService } from "../services/authService";

export const useLogout = () => {

    const navigate = useNavigate();

    const [ loading, setLoading ] = useState(false);

    const logout = async () => {

        try {

            await logoutService();
            navigate("/login", {replace: true});
            
        } catch (error) {
            console.log("Error: "+ error);
        } finally {
            setLoading(false);
        }

    }

    return {

        loading,
        logout

    }

}