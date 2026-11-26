# Serving the interaction model on Modal

The sft_v3b LoRA is merged into Qwen/Qwen3.6-35B-A3B once (`modal_prepare.py`, which runs tinker-cookbook's merge), then
served with SGLang on 2x A100-80GB. Training stays on Tinker. Run these on your Mac, from `backend/`.

1. One-time Modal login:
   `uv run --with modal modal setup`
2. Export your keys for this shell (prepare needs TINKER_API_KEY; HF_TOKEN only if the model is gated):
   `set -a; source ../.env; set +a`
3. Merge (one time per checkpoint; about 15-40 min on an H100, roughly $1-3 of Modal time plus a small Tinker
   export). It runs detached on Modal, so you can close the terminal; follow it with `modal app logs <app id>`:
   ```
   uv run --with modal modal run --detach ../serving/modal_prepare.py
   ```
   (Defaults: the sft_v3b `weights/final` checkpoint, named `sft-v3b`. Override with `TINKER_PATH=... NAME=...`.)
4. Deploy the server (prints the URL):
   `uv run --with modal modal deploy ../serving/modal_serve.py`
5. In the Modal dashboard, create a proxy auth token (Settings -> Proxy Auth Tokens). Then put these in `.env`:
   ```
   INFERENCE_BACKEND=modal
   MODAL_URL=https://...modal.run
   MODAL_KEY=wk-...
   MODAL_SECRET=ws-...
   ```
6. Check parity before using it live: `bash ../data/synth/v3/eval_v3b_modal.sh`. The modal column
   should match the sft_v3b column. Then restart the backend; it prints `inference: modal ...`.

Cost: 2x A100-80GB is about $5/hour while a replica is up (about $2.50 per 30-minute session); it scales
to zero 5 minutes after the last request. The first request after that waits for a cold start (several
minutes while the model loads). Switch back any time with `INFERENCE_BACKEND=tinker`.

A new checkpoint: `TINKER_PATH=tinker://<run>/weights/<name> NAME=<name> modal run --detach ../serving/modal_prepare.py`,
then `FINETUNE=<name> modal deploy ../serving/modal_serve.py`.

To stop the running server right away (it otherwise stops 5 minutes after the last request), stop its container:
`modal container list`, then `modal container stop -y <id>`. `modal app stop` removes the deployment itself.

Notes: the SGLang image is `lmsysorg/sglang:latest` (the cookbook's pinned nightly was purged from Docker Hub). On a
machine that reaches the internet only through an HTTP proxy, Modal's client needs `pip install "python-socks[asyncio]"`.
