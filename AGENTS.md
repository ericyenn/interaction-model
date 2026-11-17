# Project map and current workflow

- Read README.md and docs/training.md first. backend/app/synth/ is the active dataset and training pipeline; there is no separate root-level training pipeline.
- Application code lives in backend/app/ and frontend/src/. backend/app/model_schema.py is still required for v1 compatibility, and backend/app/schema.py is the active v2 facade. Keep both.
- docs/superpowers/ contains historical designs and implementation notes. They are background, not current instructions or a queue of unfinished tasks. Use the current input contract and code when details differ.
- The completed SFT run is sft_2000: 2,000 interaction rows (1,163 idle and 837 non-idle), 1,000 general rows, 852 held-out synthetic validation points. Do not silently rebuild it with the builder's default 50/50 idle selection; that yields a different dataset.
- Use prompt version v2 with this SFT checkpoint. The v1 model and historical probe observations do not establish this checkpoint's behavior.
- Training/validation files, traces, logs, and checkpoints metadata live under ignored data/. A fresh clone needs a separate data handoff before training. The weights themselves live on Tinker; Git does not grant checkpoint access.
- Real-trace labeling/test-set construction is paused at the user's request. Do not resume it without a request. Validation loss is not independent test accuracy.
- .env and .env.* contain local credentials; only .env.example is shareable. Never print real keys or commit private trace text.
- Backend checks: from backend/, uv run pytest -q. Frontend checks: from frontend/, npm test -- --run and npm run build. Automated tests use mocked transports; paid training/evaluation are explicit operational actions, not tests.
