# Interaction lab

A local writing playground inspired by [Rajan Agarwal's Tiny Interaction Models](https://www.rajan.sh/tiny-interaction-models). You write in one box. Instructions and writing share it, and the model works out which is which. Beside the box, six rows (`idle`, `mark`, `delegate`, `integrate`, `skip`, `respond`) show the latest decision's percentage for each action, with the chosen one set in heavier type. One status line under the box says what happened, for example `Paused · marked “October 5th”`.

## Run locally

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20.19+ or 22+, and npm.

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

Open [localhost:5173](http://localhost:5173). Both servers stay on loopback. The dev server proxies `/api` to port 8000 (set `INTERACTION_API_TARGET` to point it elsewhere).

Controls sit in the corner: **Live** follows your typing and decides automatically, **Pause** stops automatic decisions and effects, and **Step** (paused only) makes exactly one decision. **Model source** switches between **Fixture** and **Trained checkpoint**; switching starts a new session. Marks persist across reloads. Cmd/Ctrl-Z undoes your own typing; marks follow the text they cover and disappear if you delete it.

## Fixture mode

The page starts in Fixture mode: no keys, no network calls, no charges. A deterministic example policy looks for an instruction line such as `underline filler words` (or `mark animals`) that is not inside quotation marks, and marks matching words in the rest of the text, one per decision. Its percentages are illustrative and the panel labels them `example`. Fixture search uses synthetic Apollo 11 evidence to demonstrate lookup, holding and surfacing a fact.

## Trained checkpoint

**Trained checkpoint** loads a configured LoRA sampler for `Qwen/Qwen3.6-35B-A3B` on Tinker. Our current v2 SFT run and checkpoint paths are documented in [Training and evaluation](docs/training.md). Set these in `.env` at the repository root (copy `.env.example`), then restart the backend:

- `TINKER_API_KEY`: your Tinker key
- `TINKER_SAMPLER_PATH`: the checkpoint's sampler path (`tinker://…/sampler_weights/final`)
- `TINKER_BASE_MODEL`: `Qwen/Qwen3.6-35B-A3B`
- `TINKER_PROMPT_VERSION`: `v2` for our current SFT checkpoint (`v1` is only for older checkpoints)

Never paste or commit keys. The browser never sees them, and failure reasons shown in the page are redacted.

Each decision is built from a timestamped typing stream in the model's input format, following the [input contract v2](docs/superpowers/notes/input-contract-v2.md). The page samples the whole box on a fixed clock instead of sending keystrokes: once 350 ms after you start typing, then every 650 ms while you keep typing, and once 1.8 s after you stop; each sample carries the full text. The backend turns each sample into at most one stream event, with whole words only: the unfinished last word waits until the next sample or the pause. New words become a chunk, a change to the latest chunk becomes one revised chunk, an edit further back restarts the stream from the full text (noted in the session's event log), and the pause adds one `paused` event that carries the quiet time.

Decisions follow the stream, with no timer: each new event (a chunk, a revision, a pause) or lookup result asks for a decision. Only one runs at a time; events that arrive meanwhile are folded into one follow-up decision on the latest stream, never queued. A mark is applied if its words are still in the text; any other action is dropped as stale if the text changed while the model worked. The backend scores the six action names from token log-probabilities after the prefix `{"action": "`, picks the highest, and then generates the rest of the JSON with that name already filled in, so the percentages and the executed action always agree. Percentages show the model's preference among six labels, not calibrated confidence. A missing key, an invalid reply or a stale result shows as a failed or blocked decision; there is no silent fallback to fixture output.

The action contract supports marking requested spans, delegating lookups, integrating or skipping tool results, and responding after a directly addressed request when typing pauses. Live search needs Brave (below); without it a lookup fails visibly. There is no document-edit action.

The completed SFT run has held-out synthetic validation loss measurements. Action accuracy, highlight landing, and real-typing behavior have not yet been measured for this checkpoint. See [Training and evaluation](docs/training.md) for the dataset split and current status; historical checkpoint observations are not results for this model.

The prompt is capped at 3,000 tokens (the training length was 4,096; the rest is room for the answer). When the stream is longer, the oldest events after the first three are dropped, so the instruction usually stays; the current text and the assistant's earlier actions are always kept in full, and the decision says so.

`GET /api/sessions/<id>/trace` exports a session for evaluation: the contract version and fingerprint, every sample that changed the box, an ordered `ops` list (samples, lookup results, the assistant's prior actions and server restores) from which every prompt can be rebuilt byte for byte, and each decision with the exact stream the model saw, the `event_id` it was rendered at, its scores and its outcome. The session id is in the page's `localStorage` under `interaction-session`.

To recheck access after changing credentials, the opt-in probe makes three small calls under a sublimit:

```sh
cd backend
uv run python -m app.probe_trained --max-usd 0.05
```

## Spending ledger

The application allowance is $10, shared across sessions and restarts, stored in `data/playground.sqlite` (ignored by git; set `INTERACTION_DB` to use another file). Each paid request first reserves a conservative upper bound from Tinker's price table for the base model; a missing or non-positive price fails closed. Requests have a 45-second deadline. A timeout keeps the full reservation and blocks further calls on that transport, since the provider may still bill it. `GET /api/usage` reports the committed total. Usage elsewhere on your provider account is outside this ledger.

## Search

Live web search is a separate Brave adapter. Set `BRAVE_SEARCH_API_KEY` and `SEARCH_COST_USD_PER_REQUEST` (your actual per-request price) and restart. Without them a lookup produces a visible "search unavailable" result. Identical lookups are deduplicated and a context allows at most three attempts.

## Tests

```sh
cd backend
uv run pytest -q
```

```sh
cd frontend
npm test -- --run
npm run build
npx playwright install chromium
npm run test:e2e
```

The browser tests start their own backend on port 8011 and frontend on 5181 with a temporary database, so they never reuse a dev server on 8000/5173 or touch `data/playground.sqlite`. All automated tests use fixture policies or mocked transports and make no paid calls. On Node 26, run frontend unit tests with `NODE_OPTIONS=--no-experimental-webstorage npm test -- --run` so jsdom supplies browser storage; Node 22 is the recommended development version.

## Training and evaluation tooling

Use `backend/app/synth/` for generation, review, dataset builds, training, and evaluation. The authoritative training entry point is `python -m app.synth.train.train_sft`; the primary behavioral evaluator is `python -m app.synth.run_eval`. Read [Training and evaluation](docs/training.md) before running either. Datasets, credentials, and checkpoint weights are not included in this repository.

The old root-level training scripts, old result logs, unused fixture file, and exported patch files have been removed from the project. Historical design documents are indexed in [docs/README.md](docs/README.md).

Design: [one-box spec](docs/superpowers/specs/2026-11-14-one-box-trained-model-design.md), which supersedes the interface parts of the [original design](docs/superpowers/specs/2026-11-12-interaction-webpage-design.md).
