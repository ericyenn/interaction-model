# One-box interaction lab on the trained checkpoint

Supersedes the interface and model-contract parts of `2026-11-12-interaction-webpage-design.md`. Everything else in that spec (budget ledger, session store, replay, search adapter) stays.

## Intent

The lab is a quiet place to type and watch a small model decide, step by step, whether to do anything. Two changes:

1. **One text box.** Instructions and writing share it. The model works out what is an instruction, as in Rajan Agarwal's post. No separate prompt field.
2. **The trained model.** Replace the unmodified Qwen3.5-4B baseline with a friend's LoRA-fine-tuned checkpoint (private repo `ericyenn/interaction-model`, reported 99.7% action accuracy on its normal eval and 94% on its hard eval, against 71% / 56% for the base model). It already infers instructions from the typing stream and ignores quoted ones.

The page also becomes minimal: the box, the six actions with percentages, and almost nothing else.

## Decided by the user

- Single box; instructions inferred by the model (not a `/` or `>` convention).
- Show the model's current action and the percentage for each of the six actions. Little else.
- Use the friend's trained checkpoint. Confirmed: the user's Tinker key can sample it (one probe, parsed, matched gold).
- Design is less "AI slop", more minimal.
- Training our own data, a pet, voice, timers, tab control and computer use come later and are not part of this work.

## Goals

- Typing in one box drives live decisions from the trained checkpoint.
- The six action percentages are visible for the latest decision, with the chosen action highlighted.
- Marks (underlines) appear in the text when the model decides to mark; held facts and responses appear as inline cards.
- Existing safety properties survive: spending ledger and per-request bound, stale-result rejection, no model action while state is stale, inspectable failures.

## Non-goals

- Document **edits** (for example "remove filler words"). The trained schema has no edit action: `integrate` writes a short note from a tool result, not a text replacement. The editor's replace path stays in code but is unreachable until a model that emits edits exists.
- Fine-tuning, DPO, dataset generation, pet, voice, extensions.
- Calibrated confidence. Percentages describe the model's preference among six labels, not correctness.

## Anti-goals

- A page that looks like a generic AI dashboard: gradients, glow, emoji or star icons, taglines, cards for their own sake.
- Silent fallbacks. If scoring or the checkpoint is unavailable, say so; never quietly show baseline or fixture output as if it were the trained model.
- Leaking the API key to the browser or into logs, exports, or chat.

## Interface

- One page. Left (wide): the editor, a single CodeMirror box. Right (narrow, or below on a phone): six rows, one per action (`idle`, `mark`, `delegate`, `integrate`, `skip`, `respond`), each with its percentage as plain numerals and a hairline bar. The chosen action is set in heavier type.
- Under the box: one quiet status line (for example "paused", "thinking", "marked 'um'").
- Tucked into a corner, small text: Live / Pause / Step, and a source switch (Fixture, Trained checkpoint). Step stays because inspecting one decision at a time is the main debugging tool.
- Inline: underlines in the text; held-fact and response cards beneath the paragraph they relate to, with a source link when there is one.
- Undo stays on the keyboard (Cmd-Z) with the existing undo-suppression behavior.
- Removed: header, intro and notices, prompt bar, example chips, decision-history timeline, snapshot view, "More" panel (export/import/replay/clear), footer. Their backend code stays; only the UI is removed. Clicking an older decision is out of scope; the right column always shows the latest decision.
- Look: one typeface, near-white background and near-black text with a single muted accent for underlines, generous spacing, light and dark via `prefers-color-scheme`. No icons beyond plain text.

## Model contract (from the friend's `schema.py` and `tinker_utils.py`)

- **Input:** the model receives its system prompt, then one user message made of `<stream_event index=… t+…ms source=user|tool state=active|paused revised=true|false [tool_id=… status=…]>` blocks, any `<assistant_action …>` lines for non-idle actions already taken, a `<current_text>` block, and the marker `<PREDICT_THIS_ACTION>`. The system prompt and serializer are vendored from `schema.py` unchanged so inference matches training.
- **Output:** a single JSON object whose `action` is one of the six names:
  - `idle`
  - `mark`: `kind`, `span` (exact text from `current_text`), `style` (`highlight`)
  - `delegate`: `tool` (`lookup`), `args.query`
  - `integrate`: `text`, `source` (a `tool_id`)
  - `skip`: `reason`
  - `respond`: `text`
- **Base and adapter:** Qwen/Qwen3.6-35B-A3B with the LoRA sampler path `tinker://f5a2363d-b90b-594d-b99e-f133aacac172:train:0/sampler_weights/final`, configured by environment variable, never hard-coded. Chat formatting uses the same renderer as training (`tinker_cookbook`, a no-thinking variant); the builder must verify this matches `tinker_utils.get_renderer`.

## How typing becomes the stream

- The browser sends the full current text on a short delay while typing and again after a pause (same cadence as now: first sample soon after typing begins, then periodically, then once typing stops for about 1.8 s).
- The server turns snapshots into events: the text added since the last sample is a new `user` chunk with `state=active`; a change to the previous chunk is `revised=true` with the replacement; a quiet period appends a `state=paused` event; `t_ms` is the time since the previous event. Tool results arrive as `source=tool` events with `status=lookup_ready` and a `tool_id`.
- The server keeps the event list per session and re-serializes the whole stream for each decision (successive prompts share a prefix, so Tinker prefix caching can help).
- Cap on prompt length: if the stream plus text exceeds the model limit, drop the oldest events, keep `current_text`, and record that it was truncated. (My call; see below.)

## Decision flow

1. Serialize the stream; score the six action names (see "Percentages"); choose the highest.
2. Generate the rest of the JSON with the chosen action name already filled in, so the displayed percentages and the executed action never disagree. Parse with the vendored `parse_action`; an invalid result is a visible failed decision, never guessed.
3. Rules layer before anything reaches the page: `respond` only when `state=paused`; `mark` only if `span` exists in the current text, is not already marked this session, and is not undo-suppressed; `delegate` deduplicated and capped as today; `integrate` only for a ready, non-stale lookup; stale results (text or generation changed while the model ran) are dropped and recorded as blocked. The old regex checks that tied marks to a prompt-field instruction are removed, since the model now infers instructions.
4. `mark` carries no offsets. The executor finds the `span` in the current text and marks the first occurrence not yet marked; an ambiguous or missing span is a blocked decision.

## Percentages

Probabilities come from log-probabilities of the six action names at the position right after the assistant's `{"action": "` prefix, normalized over the six. The builder checks that the six names tokenize distinctly; if two share a first token, score the full token sequences instead. Raw log-probabilities and the probability mass outside the six names are kept in the decision record, as now. Fixture mode shows its own illustrative numbers, clearly labeled.

## Backend changes (summary)

- `contracts.py`: drop `prompt`, `prompt_version`, `answered_prompt_version`; add an event list and the new action shapes; bump `schema_version`. Existing saved sessions in `data/playground.sqlite` are not migrated; the dev database is started fresh (my call).
- `prompts.py`, the digit-label scoring, and the second "parameters" call are replaced by the vendored schema and the two-step score-then-complete flow above.
- `tinker_policy.py`: sampling client created from the adapter's sampler path; model name and per-token prices for Qwen3.6-35B-A3B loaded for the spending ledger (the ledger currently assumes Qwen3.5-4B); a 45-second deadline and the uncertain-billing quarantine remain.
- `controller.py`: stream builder, new executor rules, no prompt invalidation logic.
- Fixture policy updated so the page still works with no key: it recognizes an instruction line in the box (for example "underline filler words") and marks matching words, labeled as an example.
- Search stays optional (Brave adapter); without it, `delegate` produces a visible "search unavailable" result and the stream records a failed tool event.

## Constraints

- Keys only in the backend's `.env`; browser never sees them. Servers bind to loopback.
- Spending: the existing $10 allowance and reservation ledger continue to apply; live Tinker calls reserve a conservative upper bound.
- The vendored `schema.py` comes from a private repo whose owner is the user's friend; keep the copy unmodified where possible and credit the source in a header comment.
- Latency is seconds, not streaming; decisions are serial and a newer snapshot replaces a pending one, as now.

## Verification

- Backend tests with a mocked transport: stream building (chunking, revision, pause), prompt matches the vendored serializer byte for byte, parse failures, stale-result dropping, rules layer (no respond while active, duplicate marks, quoted instruction yields idle in the fixture).
- Frontend tests and a browser test: type an instruction and text in one box, Step, the underline appears and the right column shows percentages.
- Live checks, each capped and approved: a single decision on a known example through the page, then optionally the friend's 292-example normal eval to confirm reported accuracy on this account.
- Not claimed: general model quality on real typing, since training used synthetic timings.

## Left to the builder

Component layout details, exact spacing and type, the pause timer values, stream truncation policy details, fixture-policy heuristics, how to vendor the schema (copy versus git submodule), test names.

## Answers to builder questions

- **Source files.** The friend's repo is cloned locally at `/Users/justinblakeroberts/tinkerpet/ericyenn-sft` (`schema.py`, `tinker_utils.py`, `train_sft.py`, `requirements.txt`, a working `.venv` with the Tinker packages, and a `.env` holding the key). Vendor `schema.py` from there. Do not reimplement the prompt, serializer or parser. If something differs from this clone, stop and ask.
- **Renderer, prefill and tokenization.** Use `tinker_utils.get_renderer("Qwen/Qwen3.6-35B-A3B")` (from `tinker_cookbook`, versions pinned as in his `requirements.txt`). Whether the sampler accepts a partial assistant turn, and whether the six names tokenize distinctly, are for the builder to settle with one capped probe (under $0.05, through the existing probe path and ledger). If prefill is unsupported, score the six names with the existing targeted-log-probability call (extend it to multi-token names if needed) and then generate the full JSON in a separate call; record whichever method is used. The per-request bound is sized after this probe.
- **Prices and context limit.** Load Qwen3.6-35B-A3B prices from the same Tinker pricing table the ledger already reads; if the model is missing or a price is not positive, fail closed with a visible error. Use 4,096 tokens as the prompt cap, because that was the training `max_length` in `results/sft_config.json`.
- **Stream mapping.** Ground truth is the friend's own data: `data/decisions.jsonl` and `data/sft_eval.jsonl` in the clone (already generated). Use them for fixtures and tests. Appended text is a new `active` chunk. An edit to the most recent chunk is a `revised=true` event holding the full replacement for that chunk. An edit anywhere else is outside the training distribution: start a fresh stream whose first chunk is the whole current text, and note it in the audit trail. A pause is one `paused` event per quiet period, not repeated.
- **Cards.** `integrate` and `respond` both produce inline cards. Cards belong to the session, persist until dismissed or the text they relate to is removed, and are unaffected by later decisions. The right column shows only the latest decision.
- **Old code and tests.** Update, don't delete: export/import and the stored-event code keep working on the new schema; tests tied to the prompt field and the old regex mark checks are removed or rewritten for the new rules. The replay and history UI are gone from the page but their backend stays.
- **Search and acceptance.** `BRAVE_SEARCH_API_KEY` is empty, so live search is not part of acceptance. The live check covers one `mark` decision through the page. Lookup and integrate are verified with the fixture search and a mocked transport.
- **Spending.** Every live call (the probe, the page check, the optional 292-example eval) needs the user's go-ahead when it is about to run, and counts against the $10 ledger.

### Probe findings (2026-11-14, `backend/app/probe_trained.py`, one run, cap $0.05)

- **Renderer.** `tinker_cookbook` pinned at commit `8486b8df…` (as in the friend's `requirements.txt`) recommends `qwen3_5`, `qwen3_5_disable_thinking`, `qwen3_5_preserve_thinking` for Qwen/Qwen3.6-35B-A3B; the `tinker_utils.get_renderer` rule picks `qwen3_5_disable_thinking` (`Qwen3_5DisableThinkingRenderer`). The generation prompt ends `<|im_start|>assistant\n<think>\n\n</think>\n\n`. The probe reimplements that rule rather than importing `tinker_utils`.
- **Adapter client.** `ServiceClient.create_sampling_client(model_path=TINKER_SAMPLER_PATH, base_model=Qwen/Qwen3.6-35B-A3B)` (tinker 0.39.0 signature: `model_path`, `base_model`, `retry_config`, `record_stability_info`) works with the local key.
- **Prefill: supported.** `renderer.build_generation_prompt(messages, prefill='{"action": "')` appends four tokens `[4754, 1265, 763, 328]` (`{"`, `action`, `":`, ` "`). Greedy sampling from that prompt continued it into the full gold action and stopped with `stop_reason=stop` on `<|im_end|>` (id 248046, the renderer's only stop sequence) without passing stop sequences. For all five fixture rows, the training tokens from `build_supervised_example` begin with exactly prompt + prefill + gold name tokens, so the prefill boundary matches training.
- **Name tokens: distinct first tokens.** After the prefix: `idle` 45697, `mark` 3854, `delegate` 27310, `integrate` 390 + 55110 (`int`, `egrate`), `skip` 19974, `respond` 6604. Same ids for all five fixture rows. Only `integrate` is multi-token. Its first token `int` is unique among the six names, so its first-token probability stands for `integrate`.
- **Scoring method: targeted prompt log-probs of the six first tokens** through the existing sparse call (`TinkerTransport.score(prefix, labels)` with `prefix` = prompt + prefill), normalized with `normalize_scores`. No fallback was needed. On fixture `dr025_r0_d1` (mark_entity, gold `mark` of "October 5th"): log-probs idle −4.0185, mark −0.0185, delegate −11.8935, integrate −11.8935, skip −11.1435, respond −11.2685; normalized idle 0.0180, mark 0.9820, others 0.0000; outside-label mass 0.000359. The log-probs come in coarse steps (multiples of about 1/8 at this size, probably bf16), so the equal delegate and integrate values are not a bug.
- **Completion.** Prefill plus the chosen name (`mark`) and greedy generation gave `{"action": "mark", "kind": "date", "style": "highlight", "span": "October 5th"}`, `stop_reason=stop`. `parse_action` accepts it and it matches gold. Score then complete, as in "Decision flow", works.
- **Spend.** Three calls (score: 697 prompt tokens and 1 sampled; two completions: about 700 prompt tokens and 96 max sampled each) reserved an upper bound of $0.001198 at $0.45 / $1.335 per 1M tokens. Ledger committed total after the run: $0.004117. A per-decision bound of about 4,097 prompt + 1 sampled for scoring, and 4,096 + 256 for completion, is about $0.0018 + $0.0022 at these prices.

## My calls (change any of these)

- Score first, then complete the JSON with the chosen action pre-filled.
- Right column always shows the latest decision only; no history UI.
- Fresh development database; no migration of old sessions.
- Truncate the oldest events when the prompt gets too long.
- Keep Live/Pause/Step and the source switch, in a corner.
- Vendor `schema.py` rather than depend on the private repo at runtime.
- Edits outside the last chunk restart the stream from the full current text.
- 4,096-token prompt cap, matching training length.
- Cards persist for the session until dismissed.
- Live search is out of acceptance for now; only `mark` is checked live.
