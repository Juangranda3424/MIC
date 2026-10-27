import { Routes, Route } from "react-router-dom";
import { RequireAuth } from "./features/auth/components/RequireAuth";
import { PersistLogin } from "./features/auth/components/PersistLogin";
import { FormLogin } from "./features/auth/components/FormLogin";
import { MainLayout } from "./components/layout/MainLayout"; // Importamos el Layout
import { CamerasLayout } from "./components/layout/CamerasLayout"; // Importamos el Layout de Cámaras
import { SecurityAccess } from "./components/layout/SecurityAccess"; // Importamos el componente SecurityAccess
import { AlertsLayout } from "./components/layout/AlertsLayout"; // Importamos el historial de alertas

function App() {
  return (
    <Routes>
      {/* RUTAS PÚBLICAS */}
      <Route path="/login" element={<FormLogin />} />
      
      {/* RUTAS PROTEGIDAS CON PERSISTENCIA */}
      <Route element={<PersistLogin />}>
        <Route element={<RequireAuth />}>
          
          {/* APLICAMOS EL LAYOUT SOLO A LAS RUTAS PROTEGIDAS */}
          <Route element={<MainLayout />}>
            
            <Route path="/" element={<CamerasLayout />} />
            
            {/* Si tienes más pantallas, agrégalas aquí adentro */}
            {/* <Route path="/settings" element={<Settings />} /> */}
            <Route path="/security-access" element={<SecurityAccess />} /> {/* Ruta para la gestión de seguridad y accesos */}
            <Route path="/alerts" element={<AlertsLayout />} /> {/* Ruta para el historial de alertas */}
          
          </Route>

        </Route>
      </Route>

      {/* 404 */}
      <Route path="*" element={<h1 className="text-center mt-10 text-2xl font-bold">404 - Página no encontrada</h1>} />
    </Routes>
  );
}

export default App;