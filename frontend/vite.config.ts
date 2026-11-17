import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
// INTERACTION_API_TARGET lets the browser tests point the dev proxy at their own backend.
const api=process.env.INTERACTION_API_TARGET||'http://127.0.0.1:8000'
export default defineConfig({plugins:[react()],server:{proxy:{'/api':api}},test:{environment:'jsdom',setupFiles:['./src/__tests__/setup.ts'],include:['src/**/*.test.ts*']}})
