# Interaction Playground Implementation Plan

**Goal:** A local writing playground with a separate prompt, live action scores, search activity, and Live/Pause/Step controls.

**Stack:** React + TypeScript + CodeMirror; Python + FastAPI + SQLite; Qwen3.5-4B via Tinker.

**Design:** [Full specification](../specs/2026-11-12-interaction-webpage-design.md). Use it for detailed behavior; this plan gives the build order.

## Constraints

- Show all six actions: `idle`, `mark`, `delegate`, `integrate`, `skip`, `respond`. No action toggles.
- Use `Qwen/Qwen3.5-4B`; defer training, the friend's model, pets, voice, and browser/desktop control.
- Keep credentials on the backend. Run locally and label fixture data clearly.
- Enforce the initial \(\$10\) allowance across model scoring, generation, and searches, including after restarts.
- Show probabilities derived from model scores, never model-written confidence percentages. Verify Tinker's scoring support before claiming live functionality.

## Build steps

### 1. Build the interface and shared contracts

- [x] Create the document editor, separate prompt, six-action inspector, and Live/Pause/Step controls using labeled example data.
- [x] Define versioned snapshots, decisions, scores, tool results, and editor effects in `backend/app/contracts.py` and `frontend/src/contracts.ts`.
- [x] Check that the layout exposes every action without permission switches.

### 2. Add sessions and budget tracking

- [x] Store ordered events, document revisions, prompt versions, and spending in SQLite.
- [x] Add session commands, an SSE event stream, effect acknowledgements, and export/import routes.
- [x] Reserve request costs before dispatch; retain reservations when billing is uncertain. Clearing a session must not reset spending.
- [x] Test restart persistence, concurrent reservations, and reconnect deduplication.

### 3. Connect Tinker and action scoring

- [x] Reuse a Qwen3.5-4B sampling client and its chat template with thinking disabled. Do not create a training client.
- [x] Map six single-token labels to the actions. Score all six at the same continuation boundary using targeted token log probabilities; normalize within that label set and retain outside-label mass.
- [x] Choose the highest-scoring action, then generate bounded JSON parameters for that action. Missing scores or invalid output produce a visible failure, not an executed action.
- [x] Test token boundaries, score normalization, missing values, and malformed JSON with a fake transport.
- [x] Provide an opt-in live capability probe capped at \(\$0.05\), included in the existing allowance. Credentials and verified pricing are required first.

### 4. Implement live and step behavior

- [x] Allow one in-flight decision and keep only the latest pending snapshot. Start with 1.5-second automatic spacing and a 1.2-second typing-pause threshold; do not poll unchanged text.
- [x] Pause invalidates automatic effects. Step runs one complete decision from current state and remains paused; tool completion while paused does not trigger another decision.
- [x] Validate prompt scope, revision, exact text/ranges, tool readiness, and duplicate effects before execution. Recheck editor effects in the browser and record execution only after acknowledgement.
- [x] Test typing/inference races, prompt cancellation, delayed tool results, and duplicate responses.

### 5. Finish editor actions and the inspector

- [x] Implement marks, requested edits, and undo/redo. Undo must not immediately retrigger the same edit.
- [x] Show action probabilities, chosen action, execution outcome, searches, and a selectable decision timeline—including idle decisions.
- [x] Label scores “Probability among six action labels.” Expose raw scores, outside-label mass, and data provenance in details.
- [x] Historical selection shows a frozen snapshot without changing the live document. Test emoji offsets, repeated phrases, stale edits, and history selection.

### 6. Add search

- [x] Implement a separate Brave Search adapter with configurable credentials/pricing, bounded results, and pending-query deduplication. Missing setup appears as unavailable.
- [x] Return tool results to the event stream. Show sourced fact cards at appropriate pauses; discard redundant or stale results.
- [x] Test failed searches, unsupported facts, quoted instructions in results, and answers the writer supplies before a lookup finishes.

### 7. Add replay and verify the complete flow

- [x] Support read-only replay, export/import, and usage details. Replay makes no model/search calls.
- [x] Test underline, remove/undo, cancel/revise, idle, pause/step, held/stale facts, missing scores, and exhausted budget end to end using fixtures.
- [x] Run backend tests, frontend tests, the frontend production build, Playwright checks, and `git diff --check`.
- [x] Document local setup and optional live testing. Report fixture checks separately from verified Tinker/search behavior.

## Implementation notes

Use `backend/app/{store,budget,tinker_policy,controller,search}.py` for backend responsibilities and `frontend/src/{DocumentEditor,Inspector,Replay}.tsx` for the main UI. Keep wire fields in snake_case with `schema_version=1`; use UTF-16 editor offsets. Bound document input to 8,000 UTF-16 units, model context to 8,192 tokens, and generated parameters to 256 tokens. Search returns at most five sources with 1,000-character excerpts. Reject oversized input visibly rather than silently truncating it.

Write focused behavior tests before each component, then implement, verify, and commit each step. Automated tests make no paid calls. Detailed action validation, lookup behavior, and scoring semantics remain in the linked specification.

**Recommended execution:** Native—implement sequentially in this session, followed by an independent review. Implementation follows plan review and the agreed execution method.
