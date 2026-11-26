# Interaction model playground

A reproduction and extension of [Rajan Agarwal's Tiny Interaction Models](https://www.rajan.sh/tiny-interaction-models):
a small fine-tuned model watches you type in one text box and decides, moment by moment, whether to do
nothing, highlight something you asked it to, look something up, drop a lookup that's no longer needed,
or reply with a result.

- **The model:** `Qwen/Qwen3.6-35B-A3B` with a LoRA adapter trained on Tinker. The current checkpoint is
  **sft_v3b** (prompt version **v3**).
- **The app:** a React page plus a FastAPI backend. The backend turns your typing into the model's event
  stream, asks the model for one action at a time, and executes it.
- **The pipeline:** synthetic typing sessions, labels, an SFT dataset, training on Tinker, and evaluation, all in
  `backend/app/synth/`.

Start with **[How it works](docs/how-it-works.md)** for the model's inputs and outputs and how the app runs it,
then **[Training and evaluation](docs/training.md)** for how the data and checkpoints were made.

## Run the app

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20.19+ or 22, npm.

```sh
cd backend
uv sync --group dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```sh
cd frontend
npm ci
npm run dev -- --port 5173
```

Open [localhost:5173](http://localhost:5173), pick a **Model source**, switch to **Live**, and type.

- **Fixture** needs no keys and makes no network calls. A toy rule-based policy marks words after an
  instruction like `underline filler words`. Use it to try the UI.
- **Trained checkpoint** runs the real model. It needs a `.env` at the repository root; see below.

The controls: **Live** decides automatically as you type, **Pause** stops it, and **Step** (while paused)
makes exactly one decision. The panel beside the box shows the latest decision's score for each action. The
status line under the box says what happened, and replies appear as cards under the box.

## Configure the trained model (`.env`)

Copy `.env.example` to `.env` at the repository root. Never commit `.env`.

| Variable | Value |
|---|---|
| `TINKER_API_KEY` | your Tinker key (the checkpoint, and the lookup agent, run on Tinker) |
| `TINKER_PROMPT_VERSION` | `v3` for sft_v3b (`v2` for the older sft_2000) |
| `TINKER_SAMPLER_PATH` | `tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/sampler_weights/final` (sft_v3b) |
| `TINKER_BASE_MODEL` | `Qwen/Qwen3.6-35B-A3B` |
| `ANSWER_MODEL` | model that answers lookups for v3 (default `Qwen/Qwen3.6-35B-A3B`, base weights on Tinker) |
| `INFERENCE_BACKEND` | `tinker` (default) or `modal` (faster; see [serving/README.md](serving/README.md)) |
| `MODAL_URL`, `MODAL_KEY`, `MODAL_SECRET` | only for `INFERENCE_BACKEND=modal`: the endpoint and its proxy-auth token |

Checkpoints live on Tinker, and a clone of this repo does not include weights. To use them you need access
to the Tinker project that owns them. The backend never sends keys to the browser, and error reasons are
redacted.

Speed: on Tinker a decision takes about 2.5 s. On the Modal server (the same model merged and served with
SGLang on 2×A100) it is a few hundred ms once warm, after a cold start of a few minutes. Setup is in
[serving/README.md](serving/README.md).

## Tests

```sh
cd backend && uv run pytest -q             # ~800 tests, all mocked: no paid calls
cd frontend && npm test -- --run && npm run build
cd frontend && npx playwright install chromium && npm run test:e2e   # browser tests on ports 8011/5181
```

On Node 26, run the frontend unit tests with `NODE_OPTIONS=--no-experimental-webstorage npm test -- --run`.

## Repository map

| Path | What it is |
|---|---|
| `backend/app/` | the app: stream builder, controller, policy, transports, action mapping |
| `backend/app/synth/` | data generation, labeling, dataset builds, training (`train/`), evaluation |
| `backend/tests/` | backend tests (pytest) |
| `frontend/src/` | the page (React + CodeMirror) |
| `serving/` | Modal serving: merge a Tinker checkpoint, then serve it with SGLang |
| `data/synth/` | scripts for the data and training runs (`v3/` is the current one). The datasets themselves are not in git |
| `docs/` | how it works, training notes, input contract, and `history/` (older design docs and plans) |
