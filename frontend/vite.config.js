import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const isPages = process.env.GITHUB_ACTIONS === 'true'
export default defineConfig({
  base: isPages ? '/signalrank/' : '/',
  plugins: [react()],
  server: { port: 3000, fs: { allow: ['..'] }, proxy: { "/api": { target: "http://localhost:8000", changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") } } },
})
