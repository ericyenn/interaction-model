import {mkdtempSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {defineConfig} from '@playwright/test'

// Own ports and a throwaway database, so the tests never reuse a dev server on 8000/5173
// (which may run older code) and never write to data/playground.sqlite.
const API_PORT=8011,WEB_PORT=5181
// Workers reload this file but never start the servers, so only the runner makes the directory.
const db=process.env.TEST_WORKER_INDEX===undefined?join(mkdtempSync(join(tmpdir(),'interaction-e2e-')),'playground.sqlite'):''
export default defineConfig({testDir:'./e2e',fullyParallel:false,workers:1,use:{baseURL:`http://127.0.0.1:${WEB_PORT}`,screenshot:'off',video:'off',trace:'off'},webServer:[
 {command:`../backend/.venv/bin/python -m uvicorn app.main:app --app-dir ../backend --host 127.0.0.1 --port ${API_PORT}`,url:`http://127.0.0.1:${API_PORT}/api/health`,reuseExistingServer:false,env:{INTERACTION_DB:db,MODEL_SOURCE:'fixture'}},
 {command:`npm run dev -- --port ${WEB_PORT} --strictPort`,url:`http://127.0.0.1:${WEB_PORT}`,reuseExistingServer:false,env:{INTERACTION_API_TARGET:`http://127.0.0.1:${API_PORT}`}},
]})
