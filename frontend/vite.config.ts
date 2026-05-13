import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'

// Backend address; override with VITE_API_BASE when fronting via nginx etc.
const API_BASE = process.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    proxy: {
      // Proxying both routes the same way means SSE stays on the same
      // origin as XHR, which avoids EventSource CORS edge cases.
      '/api': { target: API_BASE, changeOrigin: true },
      '/healthz': { target: API_BASE, changeOrigin: true },
    },
  },
})
