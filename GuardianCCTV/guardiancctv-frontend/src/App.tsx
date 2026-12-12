import { Routes, Route } from "react-router-dom";
import { RequireAuth } from "./features/auth/components/RequireAuth";
import { PersistLogin } from "./features/auth/components/PersistLogin";
import { FormLogin } from "./features/auth/components/FormLogin";
import { MainLayout } from "./components/layout/MainLayout";
import { CamerasLayout } from "./components/layout/CamerasLayout";
import { SecurityAccess } from "./components/layout/SecurityAccess";
import { AlertsLayout } from "./components/layout/AlertsLayout";
import { Unauthorized } from "./components/layout/Unauthorized";
import Landing from "./features/landing/Landing";
import { ROLES } from "./config/constants";

function App() {
  return (
    <Routes>
      {/* RUTAS PÚBLICAS */}
      <Route path="/" element={<Landing />} />
      <Route path="/login" element={<FormLogin />} />
      <Route path="/unauthorized" element={<Unauthorized />} />

      {/* RUTAS PROTEGIDAS CON PERSISTENCIA */}
      <Route element={<PersistLogin />}>

        {/* Cualquier usuario autenticado */}
        <Route element={<RequireAuth />}>
          <Route element={<MainLayout />}>
            <Route path="/dashboard" element={<CamerasLayout />} />
          </Route>
        </Route>

        {/* Solo ADMIN y SUPERVISOR */}
        <Route element={<RequireAuth allowedRoles={[ROLES.ADMIN, ROLES.SUPERVISOR]} />}>
          <Route element={<MainLayout />}>
            <Route path="/alerts" element={<AlertsLayout />} />
          </Route>
        </Route>

        {/* Solo ADMIN */}
        <Route element={<RequireAuth allowedRoles={[ROLES.ADMIN]} />}>
          <Route element={<MainLayout />}>
            <Route path="/security-access" element={<SecurityAccess />} />
          </Route>
        </Route>

      </Route>

      {/* 404 */}
      <Route
        path="*"
        element={<h1 className="text-center mt-10 text-2xl font-bold">404 - Página no encontrada</h1>}
      />
    </Routes>
  );
}

export default App;