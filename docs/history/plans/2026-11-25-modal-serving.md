# Serve the Interaction Model on Modal: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the sft_v3b interaction model on a Modal GPU, merged once from the Tinker checkpoint, so each live decision is one fast call instead of two ~2.5 s Tinker calls.

**Architecture:** tinker-cookbook already ships a Tinker → Modal recipe (`tinker_cookbook.inference.modal`, which lists Qwen/Qwen3.6-35B-A3B as tested end to end):
- its `prepare` module downloads the checkpoint, merges the LoRA into the base model, and writes the result to a Modal Volume
- our own small `serving/modal_serve.py` (adapted from its `serve.py`) runs SGLang on that model
- a new `ModalTransport` in the backend sends the app's own token ids to SGLang's native `/generate`, and gets the first-token top logprobs (action scores) and the greedy JSON in one request

Tinker stays the training platform and the default backend. The answer agent stays on Tinker for now.

**Tech Stack:** Modal, SGLang (RadixAttention prefix cache, on by default), tinker-cookbook 0.6.x `weights` + `inference.modal`, httpx, pytest.

**Spec:** this conversation's decisions:
- option B (merge once on Modal, no runtime LoRA)
- SGLang via the cookbook recipe
- training stays on Tinker
- the checkpoint is `tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final` (sampler checkpoints cannot be downloaded; `weights/` can)

## Global Constraints

- No git commits. No training.
- The paid steps (Modal GPU time, the small Tinker export) are run by the user on their Mac.
- The prompt the model sees must be byte-identical to Tinker's: the app renders token ids with `get_renderer('Qwen/Qwen3.6-35B-A3B')` and sends `input_ids`. Never send chat `messages` for decisions.
- The served model name is `sft-v3b`. The base model is `Qwen/Qwen3.6-35B-A3B`. GPU `A100-80GB:2`, `tp=2` (user's choice; the cookbook registry tests `H100:2`, and our server file overrides it). The merge (`prepare`) keeps the cookbook's H100 default unless the user asks otherwise.
- The Modal endpoint requires proxy auth: headers `Modal-Key` / `Modal-Secret`, from `.env` `MODAL_KEY` / `MODAL_SECRET`.
- `INFERENCE_BACKEND=tinker` (default) keeps today's behaviour exactly; all existing tests pass.

## Review Focus

1. A cold endpoint (503 or connect timeout while Modal starts a replica): the first decision waits (up to 10 min while warming) and fails visibly afterwards, never hangs the decision loop.
2. An action name missing from the top-k first-token logprobs gets a floor score and is never chosen over a name that is present.
3. A sample that disagrees with the scored winner falls back to one prefilled `complete` call (the same rule as the Tinker path).
4. Keys and Modal secrets never appear in decision reasons or logs (`safe_reason`).
5. One HTTP request per decision when the sample agrees, even though the policy calls `score_names` and `generate` concurrently.

---

### Task 1: Modal server file + runbook

**Files:**
- Create: `serving/modal_serve.py`. It copies the cookbook's `serve.py`, with these changes:
  - `FINETUNE` defaults to `'sft-v3b'` and `MODEL` to `'Qwen/Qwen3.6-35B-A3B'`
  - `ROUTING_REGION='us-east'`
  - `scaledown_window=5*MINUTES`
  - GPU `A100-80GB:2` with `tp=2` (overriding the registry's `H100:2`)
  - SGLang args add `--context-length 4096`
  - imports `common` from `tinker_cookbook.inference.modal.common`
- Create: `serving/README.md` (the runbook below)
- Test: `backend/tests/test_modal_serve_config.py`. It imports `serving/modal_serve.py` with `modal` stubbed via `sys.modules` and asserts the region, scaledown, model name, GPU `A100-80GB:2`, `--context-length 4096` and `--tp 2` in `launch_argv()`.

Runbook (user, on the Mac, from `backend/`):
1. `uv run --with modal modal setup`
2. `set -a; source ../.env; set +a` (exports `TINKER_API_KEY` for the export)
3. Prepare (one time, about 20–40 min on an H100 at roughly $1–3, plus a small Tinker export):
   ```
   uv run --with "tinker-cookbook[modal]" modal run -m tinker_cookbook.inference.modal.prepare --tinker-path tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final --base-model Qwen/Qwen3.6-35B-A3B --name sft-v3b
   ```
4. `uv run --with "tinker-cookbook[modal]" modal deploy ../serving/modal_serve.py` → prints the URL
5. Create a proxy auth token in the Modal dashboard. In `.env`, set:
   - `MODAL_URL`
   - `MODAL_KEY`
   - `MODAL_SECRET`
   - `INFERENCE_BACKEND=modal`
6. Cost: 2×A100-80GB is about $5/hour while a replica is up (about $2.50 per 30-minute session). It scales to zero 5 minutes after the last request.

- [ ] **Step 1:** Write the config test. Run it: FAIL (no file).
- [ ] **Step 2:** Write `serving/modal_serve.py` and the README. Run the test: PASS.

### Task 2: ModalTransport (one call per decision)

**Files:**
- Create: `backend/app/modal_transport.py`
- Test: `backend/tests/test_modal_transport.py` (httpx `MockTransport`; fake renderer and tokenizer as in `tests/test_trained_policy.py`)

**Interfaces:**
- Consumes:
  - `TrainedTransport.prefix`, `.fit`, `._name_sequences`, `first_token_labels`, `PREFILL`, `MARK_MAX_TOKENS`, `COMPLETION_MAX_TOKENS` (trained_policy.py)
  - `TrainedPolicy`'s v3 path: it calls `score_names(prefix)` and `generate(prefix)` concurrently, and `complete(prefix, name)` on disagreement
- Produces `class ModalTransport(TrainedTransport)`:
  - **`prepare()`:**
    - reads `MODAL_URL`, `MODAL_KEY`, `MODAL_SECRET`; a missing one raises `ValueError('Set MODAL_URL, MODAL_KEY and MODAL_SECRET to use the Modal backend')`
    - loads the renderer locally
    - `GET /health`, retrying 503s and connect errors every 5 s for up to `WARM_TIMEOUT_S = 600`
    - no Tinker client, no spend ledger
  - **`_first(prefix) -> dict`:** one `POST /generate` per distinct prefix, shared by concurrent callers through a cached task keyed on `tuple(prefix)`, with the body:
    ```
    {"input_ids": prefix,
     "sampling_params": {"temperature": 0, "max_new_tokens": MARK_MAX_TOKENS, "stop_token_ids": [...]},
     "return_logprob": true, "top_logprobs_num": 20, "logprob_start_len": -1}
    ```
  - **Field names:** verify `/generate`'s response fields (`meta_info.output_top_logprobs` entries `(logprob, token_id, text)`, `meta_info.finish_reason.type`, `meta_info.e2e_latency`) against the SGLang version pinned in the cookbook image (`SGLANG_TAG`), and adjust the parsing, not the interface.
  - **`score_names(prefix) -> list[float]`:**
    - takes the first output token's top logprobs, mapped onto `first_token_labels(...)` in ACTIONS order
    - a label missing from the top 20 gets `MISSING_LOGPROB = -30.0`
  - **`generate(prefix) -> str`:**
    - returns `PREFILL + decoded output`
    - raises `ValueError('Action completion was truncated')` if `finish_reason` is `length`
  - **`complete(prefix, name) -> str`:** a separate `POST /generate` with `input_ids = prefix + name_tokens`; same truncation rule
  - **Per-request timeout:** `REQUEST_TIMEOUT_S = 30`. Errors go through `safe_reason`; the Modal key and secret are redacted as well.
  - **Timing:** each request prints `[modal] <ms> ms (server <meta_info.e2e_latency> ms)`.

- [ ] **Step 1: Write failing tests:**
  - `test_one_request_when_sample_agrees`: the policy decides v3 with a mocked `/generate` → exactly 1 request, and the action parsed from it.
  - `test_missing_label_gets_floor_and_loses`
  - `test_disagreement_falls_back_to_complete`: 2 requests, the second's `input_ids` end with the name tokens.
  - `test_truncated_raises`
  - `test_cold_start_retries_then_ready`: health returns 503 twice, then 200, with the sleep patched.
  - `test_missing_env_is_a_clear_error`
  - `test_secret_not_in_reason`
  - `test_auth_headers_sent`
- [ ] **Step 2: Run:** FAIL. **Step 3: Implement.** **Step 4: Run** the new tests plus `tests/test_trained_policy.py tests/test_live_v3.py`: PASS.

### Task 3: Backend switch (app + eval)

**Files:**
- Modify: `backend/app/controller.py`: when building the default `TrainedPolicy`, use `ModalTransport(store)` if `INFERENCE_BACKEND=='modal'`, else `TrainedTransport(store)`. Read through `inference_backend()` in `modal_transport.py`; an unknown value raises `ValueError`.
- Modify: `backend/app/main.py`: print `inference: modal <MODAL_URL host>` or `inference: tinker`.
- Modify: `backend/app/synth/run_eval.py`: add `--backend tinker|modal` (default tinker). With modal, `make_transport` returns `ModalTransport(Store(...))` and no Tinker spend is recorded.
- Create: `data/synth/v3/eval_v3b_modal.sh`: runs both v3b eval sets with `--backend modal`, writes `runs/sft_v3b/eval_*_modal.json`, then runs `report_v3b.py`.
- Modify: `data/synth/v3/report_v3b.py`: adds a `modal` column when the `_modal` files exist.
- Modify: `.env.example`: `INFERENCE_BACKEND=tinker`, `MODAL_URL=`, `MODAL_KEY=`, `MODAL_SECRET=`.
- Test: `backend/tests/test_modal_transport.py`:
  - `test_backend_switch`: the env var selects the class; an unknown value raises
  - `test_run_eval_backend_flag`: `--list` with `--backend modal` makes no network call

- [ ] **Step 1: Write failing tests.** **Step 2: Run:** FAIL. **Step 3: Implement.** **Step 4: Run** the full suite (`uv run pytest -q`): PASS.

Parity check (user, after deploy): `bash data/synth/v3/eval_v3b_modal.sh`. The report's modal column should match the sft_v3b column to within a point or two per action. A large gap means the merge or the prompt differs; stop and debug before using it live.
