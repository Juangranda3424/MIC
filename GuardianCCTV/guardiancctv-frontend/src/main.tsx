import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
// Tenemos que envolver a toda la app con el AuthProvider para que cualquier componente pueda acceder al contexto de autenticación.
import { AuthProvider } from './features/auth/context/AuthProvider.tsx'
//PrimeReact
import { PrimeReactProvider } from 'primereact/api';
import 'primeicons/primeicons.css';

import './index.css'
import App from './App.tsx'

createRoot(document.getElementById('root')!).render(
  <BrowserRouter>
    <PrimeReactProvider>
      <AuthProvider>
        <App />
      </AuthProvider>
    </PrimeReactProvider>
  </BrowserRouter>
)
