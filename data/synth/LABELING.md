# Labeling handoff (Claude labelers, v3)

Labels are written by blind Claude labeler subagents, one labeling round at a time, in step mode.

## Blind labeling

A labeler opens only `rules.md` (system prompt + v3 teacher rules) and the shard files it is given. It never opens `data/synth/v3/scenarios.jsonl`, `seeds.jsonl`, `adapted*.jsonl`, `fresh*.jsonl`, `answers.jsonl`, `state.json`, `scenario_tags.json` or anything else under `data/synth/v3/run/`: labels must come from the stream alone.

## One round

1. Write the next round (from `backend/`):

       uv run python -m app.synth.build generate --step --ask-mode window \
         --scenarios ../data/synth/v3/scenarios.jsonl --out-dir ../data/synth/v3/run --eval-fraction 0.2 \
         --max-items 500 --profile calibrated [--resume]

   Use `--resume` on every call after the first. Each call replays the logged answers, imports the previous round's labels, and writes `run/rounds/round_NNN.jsonl` (plus `rules.md`). When no round is left, it writes `run/points.jsonl` and `run/report.json`.
2. Split the round into shards of at most 60 rows. Each labeler gets its shards and `rules.md`.
3. For every row, a labeler writes `{"point_id": ..., "action": {...}}` (one line per row, same order) into a shard labels file, then checks it from `backend/`:

       uv run python ../data/synth/check_labels.py SHARD.jsonl SHARD.labels.jsonl

   It fixes every FAIL or MISSING line until it prints `0 problems`. A row with a `problem` field was rejected before; fix that issue.
4. Merge the shard labels into `run/rounds/round_NNN.labels.jsonl` and run step 1 again with `--resume`.

## Reminders (all from rules.md)

- Most points are `{"action": "idle"}`. When unsure, idle.
- `delegate` `{"action": "delegate", "task": "<3-25 word self-contained request>"}`: only once a request to the assistant (or the user's own findable need) is fully typed. Never for questions to other people, quoted or rhetorical questions, half-typed requests, a need that already has an open delegate, or a request already answered or withdrawn where it first appears.
- `skip` `{"action": "skip", "source": "lookup_N", "reason": "<short>"}`: an open delegate is no longer needed (the user answered it, deleted it, moved on) or its result doesn't answer it.
- `respond` `{"action": "respond", "source": "lookup_N", "text": "<reply>"}` (v3b: the reply text was added afterwards, see merge_replies.py): a ready result whose need still stands, once the user has paused. Typing means hold (idle), unless the user is writing something that directly contradicts the result.
- `mark` as before. Priority: skip > respond > delegate > mark > idle.

## v4 reaction runs

Same flow, with `--version v4 --ask-mode boundary` on `generate` (scenarios: `data/synth/v4/scenarios.jsonl`, run dir
`data/synth/v4/run`) and `--version v4` on `check_labels.py`. `rules.md` then holds the v4 prompt and the "Reactions
(backchannel)" rules. Only clause/sentence ends and pauses are asked; every other point is idle by rule. Label as a
reader of the whole stream; the source datasets' emotion labels are never shown and never used as labels.
