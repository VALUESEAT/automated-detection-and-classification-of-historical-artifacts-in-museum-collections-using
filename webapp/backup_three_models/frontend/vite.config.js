import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// While developing, the page runs on :5173 and passes /api calls to the Python engine on :8010.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8010' } },
})
