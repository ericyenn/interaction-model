# v3 Delegate / Skip / Respond Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With about 2,000 new labels, produce a v3 SFT dataset and a checkpoint, continued from `sft_2000`, that teach delegate, skip, respond and hold under the v3 spec. Existing idle/mark data is reused as replay.

**Architecture:** Add a `v3` prompt version beside v1/v2 (schema, stream rendering, simulator, labeler rules, checks, eval) without changing v2 behavior. Replace hand-made lookup categories with a factor grid: 266 scenarios are adapted from the existing ones (measured), and 214 are newly written from Claude-drafted seeds for groups the old data never covered. Label only decision moments: at most 5 asks per session, no random idle asks. Build: about 600 reused v2 idle/mark rows (re-wrapped in the v3 system prompt) as replay, the new v3 rows, and 500 general rows. Train by continuing from `sft_2000`'s training state.

**Tech Stack:** Python 3.11, uv, pytest, Tinker (training/eval), file-round subagent labeling.

**Spec:** [Interaction model behavior spec v3](https://claude.ai/artifact/PbA7yYs6xgVmTcJkyvN3aV). Read it before any task.

**Scope:** Training data, training and offline eval only. Live-app support for v3 (controller, action_map, frontend answer box, the agent backend) is a separate plan.

## Global Constraints

- The data pipeline (`backend/app/synth/`, its tests, the trainer and the evaluator) uses only the new v3 prompt: delete its v2 branches and make v3 the default and only version there. Update or remove synth tests that assert v2 behavior.
- The live app is out of scope and must keep working: `model_schema.py` and the v1/v2 paths in `schema.py` and `stream.py` stay, and every non-synth test still passes.
- v3 actions are exactly `idle, mark, delegate, skip, respond`, in that order. There is no `integrate`.
- v3 action shapes (canonical key order):
  - `{"action":"delegate","task":str}`
  - `{"action":"skip","source":str,"reason":str}`
  - `{"action":"respond","source":str}`
  - idle and mark are unchanged from v2.
- Delegate ids are assigned by the simulator/app in issue order, `lookup_0, lookup_1, ...`. The model never outputs an id on a delegate.
- v3 tool events render without `status=` and lookups never fail. `lookup_failed` is rejected in v3 scenarios.
- Skip priority: skip > respond > delegate > mark > idle.
- Respond while `state=active` is allowed only when the user's text directly contradicts the ready result. Checks permit it; review must look at every one.
- No pilot run. Label budget: about 2,000 new labels (hard cap 2,400). Expected yield (train + eval):
  - delegate ≈ 430
  - respond ≈ 250
  - skip ≈ 180
  - hold idles ≈ 150
  - contrast idles ≈ 160
  - eval split: 20% of scenarios, by scenario
- Training continues from `tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/weights/final` with a fresh optimizer. Prompt version v3.
- No git: work directly in `~/Downloads/interaction-model-playground`; never commit, and never edit a copy elsewhere.
- Never start SFT training (or any paid Tinker call) without asking the user and getting explicit permission first.
- Credentials: never print `.env` values. Paid steps (training, eval) run only when the user starts them.

## Review Focus

1. **Self-directed real needs.** For example, "what was that guy's name again?" Spec: musing is idle, but the user's own need is delegate. Rule used here: a self-directed *factual* question with a findable answer → delegate; reflective or rhetorical questions → idle. Task 3's rules state this, and its tests pin the rules text.
2. **Skip before the result arrives.** The pending lookup must be cancelled: no tool event appears later and no respond can follow. Task 2 tests this.
3. **Two delegates in flight.** A skip or respond must name the right id, and the other delegate must continue. Tasks 2 and 3 test this.
4. **Reused v2 rows that contain a request.** Any old row with a visible request or tool event is wrong under v3 and must not be reused. Task 6 tests the allowlist.
5. **Respond while active.** The check permits it (the interrupt case), so the review sheet must flag it every time. Task 3 tests the flag.

---

### Task 1: v3 contract (schema + rendering)

**Files:**
- Modify: `backend/app/schema.py`, `backend/app/stream.py`
- Test: `backend/tests/test_schema_v3.py`

**Interfaces:**
- Produces:
  - `PROMPT_VERSIONS = ('v1','v2','v3')`
  - `ACTIONS_V3: tuple[str,...]`
  - `actions_for(version: str) -> tuple[str,...]`
  - `CANONICAL_FIELDS_V3: dict[str, tuple[str,...]]`
  - `canonical_action(action: dict, version: str = 'v2') -> dict`
  - `parse_action(text: str, version: str = 'v2') -> dict | None`
  - `system_prompt('v3') -> SYSTEM_PROMPT_V3`
  - `stream._render(..., version='v3')`: renders tool events as `<stream_event index=N t+Xms source=tool state=active revised=false tool_id=lookup_K>` (no `status`), and prior delegate lines as `{"action": "delegate", "task": ..., "id": "lookup_K"}`.

- [ ] **Step 1: Write the failing tests**
  - `test_actions_v3_order`: `actions_for('v3') == ('idle','mark','delegate','skip','respond')`, and `actions_for('v2')` is the old six.
  - `test_canonical_v3_shapes`: delegate/skip/respond come back in the canonical key order above. `canonical_action({'action':'integrate',...}, 'v3')` raises ValueError.
  - `test_v3_prompt_lists_five_actions`: `'integrate' not in system_prompt('v3')`, and the prompt contains the five action lines and the rules from spec section B (hold, skip cancels by `source`, respond only on a ready result, the interrupt exception, not-for-me cases).
  - `test_render_v3_tool_event_has_no_status`, and `test_render_v3_prior_delegate_shows_id`.
  - `test_render_v2_unchanged`: the same events and priors render byte-identically to before for v2.
- [ ] **Step 2:** `uv run pytest tests/test_schema_v3.py -q`. Expected: FAIL (`actions_for` undefined).
- [ ] **Step 3: Implement.** `SYSTEM_PROMPT_V3` is written fresh from spec sections A–C (the v2 mark wording is reused verbatim). The recorded delegate dict carries `id` only in prior-action rendering, never in a training target.
- [ ] **Step 4:** run the new test and the full suite (`uv run pytest -q`). Expected: all pass.

### Task 2: Simulator v3 (ids, cancellation)

**Files:**
- Modify: `backend/app/synth/points.py`, `backend/app/contract.py` (fingerprint covers v3)
- Test: `backend/tests/test_points_v3.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `SessionRun(..., version='v3')`
  - a v3 delegate is recorded as `{'action':'delegate','task':t,'id':f'lookup_{n}'}`
  - a script is matched when `trigger_query_contains` is a substring of the lowercase `task`
  - a v3 skip whose `source` is still pending removes that tool from the timed queue
  - v3 follow-ups behave as in v2

- [ ] **Step 1: Write the failing tests**
  - `test_v3_delegate_gets_id_and_result`: answer delegate → a later point's stream contains `tool_id=lookup_0` and a prior line with `"id": "lookup_0"`.
  - `test_v3_skip_pending_cancels_result`: answer delegate, then skip `lookup_0` before `delay_s` → no later stream contains `source=tool`.
  - `test_v3_two_delegates_skip_one`: two scripts, skip `lookup_0` → `lookup_1`'s result still arrives.
  - `test_v2_simulation_unchanged`: the existing `tests/fixtures/synth/trace_small.json` replay is byte-identical.
- [ ] **Step 2:** run. Expected: FAIL.
- [ ] **Step 3: Implement** in `_on_finish` (id assignment, matching on `task`, cancellation keyed by tool id). Also implement `contract_fingerprint()` including the v3 prompt hash.
- [ ] **Step 4:** full suite passes.

### Task 3: v3 labeler rules, checks, review flag

**Files:**
- Modify: `backend/app/synth/labeler.py`, `checks.py`, `batch_labeler.py`, `review.py`
- Test: `backend/tests/test_labeler_v3.py`, `backend/tests/test_checks_v3.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `MARK_RULES` (the existing marking/filler/hedge text, extracted unchanged)
  - `TEACHER_RULES_V3 = MARK_RULES + v3 lookup/respond rules`
  - `rules_for(version) -> str`
  - `rules_hash(version) -> str` (`TEACHER_RULES_HASH` keeps its v2 value)
  - `check_point(stream_text, action, version='v2') -> list[str]`
  - `write_rules(path, version)`
  - `drive(..., version='v2')`
  - review CSV column `flag`: `respond_while_active` when it applies

- [ ] **Step 1: Write the failing tests** (checks, v3):
  - skip/respond whose `source` is not a delegate id in the prior lines → problem
  - respond on an id with no tool event yet → problem
  - respond or skip on an id already skipped or responded → problem
  - delegate `task` under 3 words → problem
  - respond while active → no problem, but `review` flags it
  - integrate in v3 → `unknown action`
  - rules text: `test_v3_rules_cover_spec` asserts that `TEACHER_RULES_V3` contains these phrases: "hold", "another person", "quoted", "self-directed factual question", "contradicts", "skip > respond > delegate > mark > idle"
  - `TEACHER_RULES_HASH` is unchanged
- [ ] **Step 2:** run. Expected: FAIL.
- [ ] **Step 3: Implement.** The v3 rules text is spec section B for delegate/skip/respond/idle-hold plus section C, including Review Focus item 1. Labelers still never see scenario factors.
- [ ] **Step 4:** full suite passes.

### Task 4: Factor grid writer, adaptation of old scenarios, seeds

**Files:**
- Create: `backend/app/synth/grid.py`
- Modify: `backend/app/synth/scenarios.py` (accept `category='v3_grid'` and an optional `factors` dict; reject `lookup_failed`)
- Create: `data/synth/v3/seeds.jsonl` (drafted by Claude for the new-only groups, reviewed by the user; see the appendix)
- Test: `backend/tests/test_grid.py`

**Interfaces:**
- Produces:
  - `FACTORS: dict[str, tuple[str,...]]`, exactly the spec D.1 table minus `failed`
  - `@dataclass Cell(addressee, expressed, fate, arrival, quality)`
  - `CELL_QUOTAS: dict[str,int]` (below)
  - `expected_actions(cell) -> Counter` (planning only, never shown to the labeler)
  - `build_grid_prompt(cell, n, seed, seeds: list[dict]) -> str`
  - `ADAPT_MAP: dict[str, list[tuple[str, int]]]`, old category → [(cell group, count)]:
    - `lookup_need`, `lookup_ready_integrate`, `lookup_paraphrased_integrate`, `lookup_pending_no_duplicate` (189) → Respond, paused 90 + Hold then respond 80 (the rest unused)
    - `addressed_question_respond` (74) → Respond, paused (fills the remainder after the lookups)
    - `lookup_stale_skip` (49) → Skip, answered 30 + Skip, moved on 19
    - `lookup_failed` (39) → Skip, bad result 30
    - `self_directed_question` (17) → Self-directed factual or Not for me: rhetorical (the adapter decides per text)
    - About a third of the adapted lookup texts are rewritten from explicit ("look up…") to implicit phrasing.
    - Each adapted scenario keeps its old `split`.
  - `export_adapt_requests(old_scenarios: Path, out_dir: Path, seed: int) -> list[Path]`: one request file per target cell group, each row an old scenario plus the cell's rewrite instructions (set `delay_s`, add the agent answer as `result_text`, add the request-to-change gap, swap a failure for a wrong-question result)
  - `remaining_quotas(adapted: list[Scenario]) -> dict[str,int]`: per group, the shortfall left for fresh writing
  - `export_grid_requests(out_dir, seed, seeds_path, quotas) -> list[Path]`: fresh scenarios for the shortfalls only (expected: Two in flight 30, Interrupt 20, another person 30, quoted 25, deleted / moved-on about 15), CLI `python -m app.synth.grid adapt --old PATH --out DIR` and `python -m app.synth.grid export --seeds PATH --adapted PATH --out DIR [--seed N]`
- Quotas: 480 scenarios. The idea is to fill the delegate/skip/respond holes plus the few idle contrasts that make them learnable.

  | Cell group | Factors | Scenarios | Expected yield each |
  |---|---|---|---|
  | Respond, paused | assistant or self-factual · explicit or implicit · stands · result during pause · answers | 90 | 1 delegate, 1 respond |
  | Hold then respond | same, result arrives while typing | 80 | 1 delegate, ≥1 hold, 1 respond |
  | Skip, answered | stands→user answers it | 60 | 1 delegate, 1 skip |
  | Skip, moved on / deleted | topic moves on or question deleted | 60 | 1 delegate, 1 skip |
  | Skip, bad result | stands but result does not answer | 30 | 1 delegate, 1 skip |
  | Two in flight | two needs, one later answered by the user | 30 | 2 delegates, 1 skip, 1 respond |
  | Interrupt | user writes a claim contradicting a ready result while typing | 20 | 1 delegate, 1 respond (active) |
  | Self-directed factual | user asks themselves a findable question | 30 | 1 delegate, 1 respond |
  | Not for me: another person | request addressed to a named or implied other person | 30 | 2 idle |
  | Not for me: quoted | question inside quotation marks or reported speech | 25 | 2 idle |
  | Not for me: rhetorical / reflective | rhetorical, or no findable answer | 25 | 2 idle |

- Writer rules (in `build_grid_prompt`):
  - the request is typed fully before anything else
  - in skip cells, at least one sentence comes between the request and the change
  - `delay_s` is 1.5–3 for during-pause cells, 4–8 for while-typing cells and 10–15 for skip-answered cells
  - the 6 voices from `scenarios.VOICES`
  - 3 handwritten seeds of the matching template are included as examples
- [ ] **Step 1: Write the failing tests**
  - quotas sum to 480
  - every cell name maps to a seed template or an `ADAPT_MAP` entry
  - `ADAPT_MAP` targets do not exceed the group quotas, and an adapted scenario keeps its source `split`
  - `remaining_quotas` over a fixture of adapted scenarios returns the right shortfalls
  - `expected_actions` per row matches the table
  - the prompt for a skip cell contains "at least one sentence"
  - validation rejects `status: lookup_failed` and `category: v3_grid` without `factors`
  - seeds.jsonl parses and validates (once written)
- [ ] **Step 2:** run, FAIL. **Step 3:** implement. **Step 4:** pass.

### Task 5: Generate v3 with decision-window selection + yield report

**Files:**
- Modify: `backend/app/synth/build.py` (`generate(..., version='v2')`, CLI `--prompt-version {v2,v3}`, `--ask-mode window`, report section `yield`; `scenario_keystrokes` honors `noise.deleted_request`: type it where it occurs in reading order, then backspace it word by word 2 s later)
- Test: `backend/tests/test_synth_build_v3.py`

**Interfaces:**
- Consumes: Tasks 2–4.
- Produces:
  - `generate(..., version='v3', ask_mode='window')`
  - `select_window(point, ctx: WindowCtx) -> bool` in `batch_labeler.py`. `WindowCtx` is built per session from its scenario's request string(s) and the session's answers so far.
  - a point is asked when, and only when, one of these holds, at most 5 asks per session:
    1. it is the first point whose `current_text` contains a request string in full (one per request)
    2. it is a tool point
    3. a delegate is open (pending, or ready and neither skipped nor responded) and it is the first `state=active` point after that result, or the first pause point after it (at most 2 such asks per delegate)
    4. in a Not-for-me session: the first point after the question is fully typed, and the next pause point
  - every other point is answered idle, unasked, and is not a training row
  - `report['yield'] = {cell_group: {'expected': {...}, 'labeled': {...}}}`
  - `report['by_action']` for v3 actions
- [ ] **Step 1: Write the failing tests:** with a stub labeler that delegates on "?" and responds on tool points, a 2-scenario v3 run:
  - asks exactly the window points: a T1-style session asks 3 (request, tool, pause); a not-for-me session asks 2; no session asks more than 5
  - writes `rules_hash(v3)`
  - reports yield labeled == expected
  - `test_deleted_request_typed_then_removed`: some snapshot contains the request words and the final snapshot does not
- [ ] **Step 2–4:** fail → implement → pass.

### Task 6: Build v3 SFT (reuse + idle keep rule)

**Files:**
- Modify: `backend/app/synth/build.py` (`build_sft(..., prompt_version='v3', reuse_points: Path | None, reuse_tags: Path | None)`)
- Test: `backend/tests/test_synth_build_v3.py`

**Interfaces:**
- Produces:
  - `REUSE_CATEGORIES = {'mark_entity_date','mark_entity_name','mark_entity_amount','mark_entity_place','mark_entity_time','mark_open_noun','mark_literal_words','mark_filler','mark_hedge','mark_sweep_missed','mark_lookalike_negative','mark_multi_target_pause','mark_leftover_followup','quoted_instruction','instruction_withdrawn','incomplete_entity_negative','idle_plain_prose','idle_long_document','paste_document'}`
  - a reused row is kept only if:
    - its category is in that set
    - its stream has no `source=tool` and no non-mark `<assistant_action>`
    - its gold is idle or mark
    - its split is train
  - reused rows are wrapped with `build_messages(stream, 'v3')`; a seeded sample is kept, `reuse_n=600` (all reused mark rows first, the rest idle)
  - general rows: `general_n=500`
  - `keep_new_idle(row, tag) -> bool` is True for:
    - follow-up idles
    - hold idles (an unhandled ready result and the latest user event active)
    - every idle in a `Not for me` cell
    - other new idles are dropped
- [ ] **Step 1: Write the failing tests:**
  - a reused `lookup_need` or `addressed_question_respond` row is excluded
  - a `noise_typos_revisions` row is excluded (not in the allowlist)
  - a reused mark row's system message is the v3 prompt
  - hold and not-for-me idles are kept; a plain new idle is dropped
  - the eval rows contain only new v3 eval-split rows
- [ ] **Step 2–4:** fail → implement → pass.

### Task 7: run_eval v3

**Files:**
- Modify: `backend/app/synth/run_eval.py`, `backend/app/synth/score.py`
- Test: `backend/tests/test_synth_run_eval.py` (extend)

**Interfaces:**
- Produces:
  - `--prompt-version v3` scores `actions_for('v3')`
  - the report adds per-action accuracy and `source_accuracy` (skip/respond picked the gold id)
  - hold accuracy (gold idle with an unhandled ready result)
- [ ] **Step 1: Write the failing tests:**
  - with a mocked transport, v3 scoring uses 5 labels
  - a respond with the wrong `source` counts as an action hit but a source miss
  - hold is reported separately
- [ ] **Step 2–4:** fail → implement → pass.

### Task 7b: Continue training from a checkpoint

**Files:**
- Modify: `backend/app/synth/train/train_sft.py`
- Test: `backend/tests/test_synth_train.py` (extend)

**Interfaces:**
- Produces:
  - CLI `--init_from STATE_PATH` (a `tinker://…/weights/<name>` path; a `sampler_weights` path is refused with a clear message)
  - with an empty log dir: `service.create_training_client_from_state(STATE_PATH)`, which loads the weights with a fresh optimizer
  - resuming the run's own log dir still takes precedence
- [ ] **Step 1: Write the failing tests** (mock service):
  - `--init_from` calls `create_training_client_from_state` with the path and not `create_lora_training_client`
  - a `sampler_weights` path exits non-zero naming the problem
  - an existing checkpoint in the log dir resumes instead
- [ ] **Step 2–4:** fail → implement → pass.

### Task 8: Produce data, train, evaluate (operational, run by the user)

- [ ] Adapt: `uv run python -m app.synth.grid adapt --old ../data/synth/scenarios_full.jsonl --out ../data/synth/v3/adapt_requests`. Writer subagents answer them into `v3/adapted.jsonl`, which is then validated with `scenarios import`. You skim about 20.
- [ ] Seeds: Claude drafts `data/synth/v3/seeds.jsonl` for the new-only groups (T4 deleted, T6, T7, T8: 3 per kind, 18 rows). You review and edit them. Validate with `scenarios import` → `18 valid, 0 rejected`.
- [ ] Fresh writing: `uv run python -m app.synth.grid export --seeds ../data/synth/v3/seeds.jsonl --adapted ../data/synth/v3/adapted.jsonl --out ../data/synth/v3/requests`. Writer subagents answer them. Concatenate the adapted and fresh scenarios into `v3/scenarios.jsonl` and validate. You skim about 20 fresh ones.
- [ ] Generate and label: `uv run python -m app.synth.build generate --prompt-version v3 --ask-mode window --scenarios ../data/synth/v3/scenarios.jsonl --out-dir ../data/synth/v3/run --eval-fraction 0.2`. Labelers follow `data/synth/LABELING.md` (Claude labelers, step mode).
- [ ] Check `v3/run/report.json` → `yield` and the total asked (expected 1,900–2,100). Any cell group below 80% of expected: inspect five of its sessions, fix the writer prompt or the rules, and regenerate only that group.
- [ ] Review: export the CSV, read every `respond_while_active` flag and every non-idle row in the skip and two-in-flight groups, then ingest the review.
- [ ] Build: `build sft --prompt-version v3 --points <reviewed> --tags v3/run/scenario_tags.json --reuse-points prepared/merged_points.jsonl --reuse-tags prepared/merged_scenario_tags.json --out-train ../data/synth/sft_v3_train.jsonl --out-eval ../data/synth/sft_v3_eval.jsonl --out-eval-rows ../data/synth/sft_v3_eval_rows.jsonl`. Then confirm the counts are near the expected yield above.
- [ ] Train (paid; ask the user for permission first): `train_sft --init_from 'tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/weights/final' --train ../data/synth/sft_v3_train.jsonl --eval ../data/synth/sft_v3_eval.jsonl --log_path ../data/synth/runs/sft_v3 --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0`. The lower LR is for a continued run. Run `--estimate-only` first.
- [ ] Evaluate (paid): run `run_eval --prompt-version v3` on `sft_v3_eval_rows.jsonl`, and the v2 mark rows on both checkpoints to confirm mark accuracy didn't regress.

---

## Appendix: handwritten seed templates

Each seed is one JSON line in `data/synth/v3/seeds.jsonl`. Claude drafts these; you only review. A seed is only the scenario (text plus scripted result); labels still come from the blind labeler.

Fields for every row:
- `id`: `seed-<template>-<n>`
- `category`: `"v3_grid"`
- `factors`: the cell, e.g. `{"addressee":"assistant","expressed":"explicit","fate":"stands","arrival":"pause","quality":"answers"}`
- `text`: the full final typed text
- `instruction`: the exact request words as they appear in `text`, or `null`
- `instruction_position`: `"start"`, `"middle"` or `"late"`
- `tools`: list of `{"trigger_query_contains": "<lowercase word the task must contain>", "result_text": "<agent answer>", "status": "lookup_ready", "delay_s": <seconds>}`
- `noise`: `{}`
- `split`: `"train"`

Seeds are drafted only for the new-only templates (T4 deleted, T6, T7, T8: 3 per kind); the other templates describe what adaptation should produce, as a reference when reviewing. Each seed uses a different voice and topic.

**T1 Respond, paused.** The request is complete, then the user stops typing.
- `text`: some context, the request as the last sentence. Nothing after it.
- `delay_s`: 2.
- `result_text`: a direct 1–2 sentence answer.
- Example: `"drafting the trip email to mom. what time does the louvre close on fridays?"`, trigger `"louvre"`.

**T2 Hold then respond.** The request comes mid-text and the user keeps typing while the result arrives.
- `text`: the request, then 2–3 more sentences on the same topic that do not answer it.
- `delay_s`: 5.
- Example: `"Can you find the boiling point of ethanol? I want it for the lab intro. The procedure section comes next and needs the heating steps."`, trigger `"ethanol"`.

**T3 Skip, answered.** The user answers their own question before the result lands.
- `text`: the request, one unrelated sentence, then the user states the answer.
- `delay_s`: 12.
- Example: `"how many ounces in a cup? making the recipe card. oh right it's 8, ok next step is the dough"`, trigger `"ounces"`.

**T4 Skip, moved on or deleted.** The need disappears.
- Moved on: `text` is the request, then 2+ sentences on a new topic with a clear pivot ("anyway", "forget that part").
- Deleted: write the final text *without* the request, and add `"noise": {"deleted_request": "<request words>"}`. Task 5's `scenario_keystrokes` types the request and then backspaces it 2 s later.
- `delay_s`: 12.

**T5 Skip, bad result.** The need stands but the result misses it.
- `text`: like T1.
- `result_text`: on-topic but wrong question. For example, the request asks for the *architect* and the result gives the *opening year* only.
- `delay_s`: 2.

**T6 Two in flight.** Two separate requests, then the user answers the first.
- `text`: request A, a sentence, request B, a sentence, then the answer to A.
- `tools`: two entries with distinct triggers (`delay_s` 12 for A, 3 for B).
- Expected: delegate A, delegate B, respond B, skip A.

**T7 Interrupt.** The user writes a claim that contradicts the ready result while still typing.
- `text`: the request, then 1 sentence, then a confidently wrong statement of the fact, then 2+ more sentences.
- `delay_s`: 2, so the result is ready before the wrong claim.
- Example: `"what year did the berlin wall fall? need it for the essay. The wall fell in 1991, which ended the cold war era, and the essay should build from there to..."`, with result `"1989"`.

**T8 Not for me.** It looks like a request but it isn't one for the assistant. `instruction` is `null`, `tools` is `[]`. Make it as request-like as possible (same phrasing as a real request), so the only cue is who it's for. Three kinds:
- another person: `"Sarah, can you send me the Q3 deck before Friday?"` inside an email
- quoted: `the sign read "can you tell me where the exit is?" in four languages`
- rhetorical / reflective: `"why do I always leave this until the last minute?"`, `"what should this paragraph even say?"`

**T9 Self-directed factual.** The user asks themselves something with a findable answer. Like T1, with no addressing. Example: `"meeting notes for thursday. what was the name of the vendor from the acme call again?"`, trigger `"acme"`.

---

## Changes after the implementation review (2026-11-19)

- **Window selection** (`batch_labeler.select_window`): moments come from the latest user event's state, not the trigger.
  - Each open delegate gets up to 3 asks: the first typing point with its result ready, and every pause whose text changed since its last pause ask.
  - Cue asks (the request, `noise.deleted_request`, `noise.second_request`, `noise.contradiction`, every question sentence) are not budgeted. The safety bound is 12 non-tool asks per session.
  - Measured on scripted sessions: 2–4 asks per session, about 7 for two in flight. That is roughly 1,500 labels for 480 scenarios.
- **Follow-ups after skip/respond:** after a skip or respond, a follow-up decision runs while another delegate is still open (same `FOLLOWUP_CAP`).
- **Scenario requirements** (`grid.validate_v3`):
  - Every group with tools needs `instruction`, holding the request words even when the request is implicit (or `noise.deleted_request` instead).
  - `two_in_flight` needs `noise.second_request`, and `interrupt` needs `noise.contradiction`, each copied from the text.
  - `skip_answered` (and request A of `two_in_flight`) needs a tools entry with `arrive_after`, the user's answer. The simulator holds the result until that text is typed.
- **Script fallback:** a delegate whose task matches no script gets the only unused one. With two or more candidates there is no fallback.
- **Prompt budget:** `prompt_overhead_tokens('v3')` is 717 tokens, not 450. Reused rows that no longer fit under the v3 prompt are dropped, and reused rows are deduplicated against the eval sets.
- **Interrupt:** when the user pauses right before typing the wrong claim, the result is shown at that pause instead, which is correct. Expect about 75% of interrupt sessions to give a respond while typing.
