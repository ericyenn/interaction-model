# v4 Backchannel Reactions: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `backchannel` action (prompt v4) end to end: schema, scoring, app, a reaction dataset built from existing corpora, Claude labels from the reader's view, a build with sft_v3b replay, training from sft_v3b, and evals.

**Architecture:** v4 is "v3 plus one action". A helper `uses_v3_stream(version)` replaces every `version == 'v3'` test, so v4 inherits v3's stream rendering, delegate ids and rules. The scorer's names become v4's six (`integrate` is dropped from scoring; `backchannel` added); v3 keeps working (its five names are a subset), while v1/v2 lose `integrate` (the user only keeps v4). New data comes from six public datasets turned into typing sessions by the existing simulator; only boundary and pause points are labeled.

**Tech Stack:** Python 3.13 backend (pytest), React/TS frontend (vitest), Tinker, Claude labelers in step mode.

**Spec:** Claude Doc "Spec: backchannel reactions (v4)" (https://claude.ai/artifact/QLWz9SbXUzkca9WCTiv3Lr).

## Global Constraints

- No training without the user's explicit permission. Minimal subagents.
- v3 keeps working until sft_v4 replaces it (the live app runs sft_v3b meanwhile); v1/v2 may lose `integrate` (only v4 matters). Existing tests keep passing except v1/v2 integrate tests, which are removed or rewritten with a Ruling.
- Action JSON (key order fixed): `{"action": "backchannel", "emotion": <joy|sadness|anger|disgust|fear|surprise>, "level": <1|2|3>, "text": <1-10 words>}`.
- Priority: skip > respond > delegate > backchannel > mark > idle. No follow-up decision after a backchannel.
- Prior backchannels render in the stream with their full text; prior responds keep rendering without text.
- Datasets, labels and run outputs stay under ignored `data/`; only scripts are tracked.
- Datasets' own emotion labels are never training targets (selection only).

## Review Focus

1. A v4 completion with `"level": "2"` (string), `4`, or an 11-word text: rejected as unparseable, never executed.
2. A v3 session after the scorer's names change: v3 never selects backchannel (argmax over its own five), the panel shows v4's six rows.
3. A backchannel decided while the user kept typing: executes (reactions may interrupt); a mark still re-places.
4. Replay rows (v3 streams) re-wrapped in v4: byte-identical streams, only the system prompt differs.
5. A source text with an assistant-directed request ("can you find…") or a mark instruction is excluded before labeling.

---

### Task 1: v4 prompt version and parsing

**Files:** Modify `backend/app/schema.py`, `backend/app/stream.py`, `backend/app/contract.py`, `backend/app/action_map.py`, `backend/app/trained_policy.py`, `backend/app/synth/points.py`, `backend/app/synth/run_eval.py`. Test: `backend/tests/test_schema_v4.py`.

**Interfaces — Produces (schema.py):**
- `PROMPT_VERSIONS = APP_PROMPT_VERSIONS = ('v1','v2','v3','v4')`; `ACTIONS_V4 = ACTIONS_V3 + ('backchannel',)`.
- `EMOTIONS = ('joy','sadness','anger','disgust','fear','surprise')`; `MAX_BACKCHANNEL_WORDS = 10`.
- `REQUIRED_KEYS_V4 = {**REQUIRED_KEYS_V3, 'backchannel': ('emotion','level','text')}`; `CANONICAL_FIELDS_V4 = {**CANONICAL_FIELDS_V3, 'backchannel': ('action','emotion','level','text')}`.
- `uses_v3_stream(version: str) -> bool` (True for v3, v4); every existing `== 'v3'` / `!= 'v3'` site in the files above uses it (19 sites today); `actions_for('v4') == ACTIONS_V4`.
- `SYSTEM_PROMPT_V4` = `SYSTEM_PROMPT_V3` with the action line `- {"action": "backchannel", "emotion": <joy|sadness|anger|disgust|fear|surprise>, "level": <1-3>, "text": <short reaction>}` inserted after the respond line, the priority line replaced by `skip > respond > delegate > backchannel > mark > idle`, and this rule bullet before it (exact copy):
  `- Backchannel to react like a friend reading over the user's shoulder, about what was just written: only at the end of a clause or sentence, right after a punchline or reveal, or at a pause; never mid-word or mid-clause. React at once, even while the user is typing, when a payoff is complete (a joke lands, a twist is revealed); when the moment is still building, or the writing is sensitive (a loss, fear for someone), stay idle until the user pauses, then react gently. Most moments get no reaction: ordinary writing stays idle unless something is genuinely funny, surprising, alarming or upsetting; leave at least a sentence or two after your last reaction, and do not repeat an emotion unless its level rises. emotion is one of the six; level 1 is mild, 3 is strong, and the text matches it; text is a short reaction, usually a few words, never more than 10, never advice, an answer or a question (that is respond).`
- `parse_action(text, 'v4')`: v3 checks plus, for backchannel, `emotion in EMOTIONS`, `level` an `int` (not bool) in 1..3, `text` a non-empty string of at most 10 whitespace-separated words; otherwise `None`.
- stream.py `_render`: for `uses_v3_stream`, a prior `respond` renders without text (as now); a prior `backchannel` renders in full.

- [ ] **Step 1: Failing tests** in `test_schema_v4.py`: `test_v4_actions`; `test_v4_parse_valid` (`{"action":"backchannel","emotion":"surprise","level":3,"text":"wait he WHAT"}` → dict); `test_v4_parse_rejects` (level `"2"`, `True`, `0`, `4`; emotion `"confusion"`; text `""`; an 11-word text → `None`); `test_v4_canonical_order` (keys `action, emotion, level, text`); `test_v4_prompt_contains_rule_and_priority`; `test_v3_prompt_unchanged` (`SYSTEM_PROMPT_V3` sha256 equals the value captured before the change); `test_v4_stream_prior_backchannel_keeps_text_respond_does_not`.
- [ ] **Step 2:** Run `uv run pytest tests/test_schema_v4.py -q`: FAIL. **Step 3:** Implement. **Step 4:** Full suite: PASS.

### Task 2: v4's six action names in contracts and scoring

**Files:** Modify `backend/app/contracts.py`, `backend/app/tinker_policy.py`, `backend/app/action_map.py`, `backend/app/trained_policy.py`, `frontend/src/contracts.ts`. Test: `backend/tests/test_live_v4.py`.

**Interfaces:**
- `ACTIONS = ('idle','mark','delegate','skip','respond','backchannel')` (integrate removed from contracts, action_map, controller and frontend); `Action` gains `emotion: str = ''`, `level: int | None = None`; validator: a backchannel needs `emotion in EMOTIONS`, `level` 1..3, non-empty `text`.
- `normalize_scores` accepts `len(ACTIONS)` values (message: "All six finite action log probabilities are required").
- `to_actions(parsed, …, version='v4')`: backchannel → `Action(kind='backchannel', emotion=…, level=…, text=…)`; others as v3.
- `TrainedPolicy` v4: argmax over `actions_for('v4')`; v3 argmax over its five (backchannel scored, never eligible).

- [ ] **Step 1: Failing tests:** `test_v4_policy_selects_backchannel`; `test_v3_never_selects_backchannel` (backchannel scored highest under v3 → v3's best name wins); `test_six_scores_required`; `test_modal_scores_six_names` (ModalTransport top logprobs include the backchannel token).
- [ ] **Step 2:** FAIL. **Step 3:** Implement (existing tests that build 6-value score lists switch to `len(ACTIONS)`). **Step 4:** Full suite + `npm test`: PASS.

### Task 3: App: execute, record, show

**Files:** Modify `backend/app/controller.py`, `backend/app/contracts.py` (`Card` gains `kind: str = ''`, `emotion: str = ''`, `level: int | None = None`), `frontend/src/App.tsx`, `frontend/src/ActionPanel.tsx`, `frontend/src/styles.css`. Test: `backend/tests/test_controller_v4.py`, `frontend/src/__tests__/shell.test.tsx`.

**Interfaces:** v4 `execute` for backchannel: appends card `{id, kind:'backchannel', text, emotion, level}`, records `{'action':'backchannel','emotion','level','text'}`, outcome `executed`, reason `Reacted`; runs while typing and when the revision moved; no follow-up. Replies get `kind:'reply'` (one utterance type, ready for "one voice" later). UI: a reaction card labeled with its emotion and level (e.g. "surprise · 3"); status line `reacted`; panel lists six rows.

- [ ] **Step 1: Failing tests:** `test_v4_backchannel_card_and_prior_line`, `test_v4_backchannel_while_typing`, `test_v4_no_followup_after_backchannel`, `test_v4_reply_card_kind`; frontend: a session with a backchannel card renders "surprise · 3" and its text.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** Both suites + `tsc -b`: PASS.

### Task 4: Source texts (download, filter, split)

**Files:** Create `data/synth/v4/download_sources.py` (HF via `huggingface_hub`, GitHub via git/raw; writes `data/synth/v4/raw/`), `backend/app/synth/sources.py`. Test: `backend/tests/test_sources.py` (tiny fixtures, no network).

**Interfaces:** `load_texts(raw_dir: Path) -> list[SourceText]` with `SourceText(id, source, text, meta)` from: TIFU (documents, 60–220 words), EmpatheticDialogues (situations, ≥ 12 words), StoryCommonsense (5 lines joined), Reddit jokes (`title + "\n" + body`), GoEmotions (comments ≥ 10 words, core Ekman labels only), ISEAR (fear, disgust only). `keyword_filter(t) -> bool`; `is_conflicting(t) -> bool` (assistant-directed requests: `can you|could you|please (find|look|check)|hey (claude|assistant)`; mark instructions: `(underline|highlight|mark) (all|every|the)`), excluded. `select(texts, quotas, seed) -> list[SourceText]` with quotas TIFU 110, EmpatheticDialogues 130, StoryCommonsense 90, jokes 120, GoEmotions 80, ISEAR 30 texts (≈ 2,000 points). `split(texts, eval_fraction=0.15, seed=0)` by text id.

- [ ] **Step 1: Failing tests:** `test_each_loader_shape`, `test_conflicting_texts_excluded`, `test_keyword_filter`, `test_quotas_and_deterministic_selection`, `test_split_by_text_id`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. Then run the download (no spend) and write `data/synth/v4/candidates.jsonl` (≈ 3× quota, for the content screen).

### Task 5: Content screen and scenarios

**Files:** Create `data/synth/v4/screen.py` (exports candidate shards; imports `{id, keep, reason}`); modify `backend/app/synth/scenarios.py` (category `v4_reaction`). Test: `backend/tests/test_v4_scenarios.py`.

**Interfaces:** Claude screens shards (drop: sexual content, slurs, gore for shock; heavy but sincere topics stay). `to_scenario(t: SourceText) -> Scenario(category='v4_reaction', text=t.text, instruction=None, tools=[], split=…, factors={'source': t.source})`. Output `data/synth/v4/scenarios.jsonl` after quotas are applied to kept texts.

- [ ] **Step 1: Failing tests:** `test_to_scenario`, `test_screen_import_rejects_unknown_ids`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Then run the screen (Claude, few shards).

### Task 6: Boundary window, v4 teacher rules, v4 checks

**Files:** Modify `backend/app/synth/batch_labeler.py` (`select_boundary(point, ctx) -> bool`, ask mode `boundary`), `backend/app/synth/build.py` (`--ask-mode boundary`, `--version v4`), `backend/app/synth/labeler.py` (`TEACHER_RULES_V4`), `backend/app/synth/checks.py` (v4 `check_point`), `data/synth/check_labels.py`, `data/synth/LABELING.md`. Test: `backend/tests/test_v4_labeling.py`.

**Interfaces:**
- `select_boundary`: asks a point when the latest user event ends at a boundary (`[.!?;:…]["')\]]*$` or a line break) or its state is `paused`; every other point is idle by rule; cap 14 asks per session.
- `TEACHER_RULES_V4` = v3 rules + a "Reactions (backchannel)" section restating the prompt rule with these worked cases: joke setup at pause → idle; punchline chunk → joy 2 "ha okay that's good"; pun → joy 1 "ugh, that's awful lol"; TIFU reveal mid-typing → surprise 3 "wait WHAT"; building sad story while typing → idle, then at the pause → sadness 2 "oh no, I'm so sorry"; routine list → idle; character angry but reader worried → fear 1 "uh oh"; plus length guidance (mostly 1–5 words, up to 10 when natural).
- `check_point(stream, action, version='v4')` adds: field validity (as `parse_action`), the boundary rule, no repeat of the last emotion unless `level` is higher.

- [ ] **Step 1: Failing tests:** `test_boundary_selection`, `test_mid_clause_backchannel_rejected`, `test_no_spacing_rule`, `test_repeat_emotion_needs_higher_level`, `test_rules_v4_contains_cases`.
- [ ] **Step 2–4:** FAIL → implement → PASS.

### Task 7: Labeling run (operational)

- [ ] Round 1 only, then **stop**: show the user ~30 labeled points (reactions and holds) for review (the spec's open item).
- [ ] After approval, finish the rounds (`generate --step --resume --version v4 --ask-mode boundary`), check every shard with `check_labels.py --version v4` until 0 problems, then report counts vs quotas (≈ 800 backchannels; each emotion present at all levels).

### Task 8: Build the v4 dataset

**Files:** Create `data/synth/v4/build_v4.py`, `data/synth/v4/check_lengths_v4.py`. Modify `backend/app/synth/build.py` (`build_sft(..., version='v4')`). Test: `backend/tests/test_synth_build_v4.py`.

**Interfaces:** train = new v4 points (train split) + all sft_v3b interaction train rows re-wrapped with `SYSTEM_PROMPT_V4` (streams byte-identical) + 300 general rows; eval = the v4 eval split; writes `data/synth/sft_v4_{train,eval,eval_rows}.jsonl`; drops ids over the 3,000-token cap (`over_cap_v4.json`, from the real-tokenizer check).

- [ ] **Step 1: Failing tests:** `test_replay_streams_identical_prompt_v4`, `test_mix_counts`, `test_eval_disjoint_texts`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Then build and run `check_lengths_v4.py`.

### Task 9: Training scripts (run only with permission)

**Files:** Create `data/synth/v4/presft_v4.sh` (tests, lengths, cost estimate) and `data/synth/v4/sft_v4.sh` (`--init_from tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --save_every 40`, log `data/synth/runs/sft_v4`); `train_sft.PROMPT_VERSION` follows the data's version.
- [ ] Run `presft_v4.sh`, show the estimate, **ask permission**; the user runs `sft_v4.sh`.

### Task 10: Evaluation

**Files:** Modify `backend/app/synth/score.py` (v4 metrics); create `data/synth/v4/eval_v4.sh`, `data/synth/v4/report_v4.py`. Test: `backend/tests/test_score_v4.py`.

**Interfaces:** `score` adds `false_reaction_rate` (predicted backchannel on gold idle), `reaction_recall`, `premature_reaction` (backchannel on gold holds before a payoff), `emotion_agreement`, `level_within_one`, `text_within_cap`. `eval_v4.sh` runs the v4 eval rows plus both sft_v3b held-out sets under the v4 prompt; `report_v4.py` compares with sft_v3b.

- [ ] **Step 1: Failing tests:** one per metric on hand-built rows. **Step 2–4:** FAIL → implement → PASS.
- [ ] After training: run `eval_v4.sh` (ask first; small Tinker or Modal cost) and report.
