import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    tailwindcss()
  ],
  
})
  

// import { defineConfig, loadEnv } from 'vite';
// import react from '@vitejs/plugin-react';

// export default defineConfig(({ mode }) => {
//   const env = loadEnv(mode, process.cwd(), '');

//   return {
//     plugins: [react()],
//     server: {
//       port: 5173,
//       proxy: {
//         // Redirige peticiones de la API REST
//         '/api': {
//           target: env.VITE_API_BASE_URL || 'http://localhost:8000',
//           changeOrigin: true,
//         },
//         // Redirige clips y estáticos servidos por FastAPI
//         '/clips': {
//           target: env.VITE_API_BASE_URL || 'http://localhost:8000',
//           changeOrigin: true,
//         },
//         // Redirige los WebSockets de video y alertas
//         '/ws': {
//           target: env.VITE_WS_BASE_URL || 'ws://localhost:8000',
//           ws: true,
//         },
//       },
//     },
//   };
// });