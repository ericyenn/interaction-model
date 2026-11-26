# v3b: respond carries the reply text

**Goal:** the interaction model writes the reply itself: `{"action": "respond", "source": "lookup_N", "text": "<reply>"}`. Retrain from `sft_2000` as `sft_v3b` on last round's data, with reply text added to the respond labels. Nothing else changes.

**Rules:** work in `~/Downloads/interaction-model-playground`, no git, test-first. Ask the user before any paid run (training, eval).

**Reply rules (spec):**
- 1–2 sentences, under 300 characters.
- Brief and friendly, matching the user's register: casual for casual typing, plain and polite for formal writing.
- Uses only facts from that lookup's result. It may refer to what the user just typed.
- For an interrupt (a contradiction): a gentle correction, e.g. "heads up, it was 1989, not 1991".

## Tasks

1. **Schema and prompt** (`schema.py`, `labeler.py`)
   - The v3 respond fields become `action, source, text`, and `text` is required.
   - The system prompt's respond line shows `text`, plus the reply rules above. The teacher rules get the same reply section.
   - Test: v3 `parse_action` / `canonical_action` accept the new shape and reject a respond without text.

2. **Earlier-action lines keep the old shape** (`stream.py`, `points.py`)
   - A respond that already happened renders as `{"action": "respond", "source": "lookup_N"}`, without the text, in later prompts.
   - This keeps every existing stream byte-identical, so nothing is re-simulated.
   - Test: a session replayed with text-bearing responds renders exactly the same streams as before.

3. **Checks** (`checks.py`, `review.py`, `score.py`)
   - The text must be non-empty and at most 300 characters.
   - `ungrounded_terms(text, result, current_text) -> list[str]`: numbers and capitalized names in the reply that appear in neither the result nor the user's text. It ignores sentence-initial words and common words. A respond with ungrounded terms fails its check.
   - Eval adds `reply_grounded` (the share of predicted responds that pass).
   - Tests: a grounded reply passes; an invented year or name fails; "Oh, yep" doesn't trip the check.

4. **Reply text for the existing labels** (one labeler subagent)
   - The 209 respond points in `data/synth/v3/run/points.jsonl` (166 train, 43 eval) get `text`.
   - The labeler sees each point's result and current text, writes the reply, and runs the checks until all pass.
   - Output: `data/synth/v3/run/points_v3b.jsonl`. Every other label is copied unchanged, with the new rules hash.

5. **Rebuild** (`build_v3.py` pointed at `points_v3b.jsonl`, writing `sft_v3b_*.jsonl`)
   - Same reuse rows (600), general rows (500) and eval split as last round.
   - The user reruns the real-tokenizer length check; any newly over-cap rows are dropped like last time.

6. **Train (paid; ask first)**
   - The same command as `sft_v3`: `--init_from` `sft_2000`, 2 epochs, lr 1e-4, batch 32.
   - New log folder `runs/sft_v3b`. About $5.

7. **Eval (paid; ask first)**
   - `run_eval --prompt-version v3` on the rebuilt eval rows.
   - Confirm the action scores match `sft_v3`, then report `reply_grounded`, with about 20 replies for the user to read.
