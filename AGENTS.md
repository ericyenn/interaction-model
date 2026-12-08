# Project map and current workflow

- Read README.md, docs/how-it-works.md and docs/training.md first.
- The current model is dpo_v2 on Tinker (DPO from sft_v41; Qwen/Qwen3.6-35B-A3B LoRA; sampler
  tinker://86e5a714-3aa7-58eb-912e-3e4cf94daf4a:train:0/sampler_weights/final), prompt version v4. DPO data and
  scripts: backend/app/synth/dpo/ and data/synth/dpo/. Actions: idle, mark,
  delegate{task}, skip{source,reason}, respond{source,text}, backchannel{emotion,level 2-3,text}. sft_v3b (v3) is
  the v3 checkpoint; sft_v41 is the SFT base of dpo_v2. v1/v2 remain supported for older checkpoints
  (TINKER_PROMPT_VERSION); keep backend/app/model_schema.py (the v1 contract) and backend/app/schema.py (v2/v3 facade).
- App code: backend/app/ and frontend/src/. Data and training pipeline: backend/app/synth/. Per-run scripts:
  data/synth/v3/ and data/synth/v4/ (current). Modal serving: serving/.
- data/ is ignored by git except its scripts; datasets, labels, run logs, traces and session databases stay local.
  Checkpoint weights live on Tinker (and the merged copy on a Modal Volume); git grants no access to either.
- .env holds credentials (Tinker, Modal); only .env.example is shareable. Never print or commit keys.
- Training, evaluation, Modal GPU time and Tinker sampling are paid. Never start an SFT run without the user's explicit
  permission. Automated tests use mocks and make no paid calls.
- Checks: from backend/, `uv run pytest -q`; from frontend/, `npm test -- --run` and `npm run build`.
- docs/history/ holds past specs and plans: background, not a queue of pending work.
