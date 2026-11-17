# Input contract v2

This is what the app feeds the trained model, written down so that the dataset generator (plan 2) produces the same streams. It is frozen: a change to any rule here is a new contract version, and data made under one version is not mixed with data made under another.

Spec: [model v2 design](../specs/2026-11-15-model-v2-design.md), section "Input contract v2". Code: `backend/app/contract.py` (constants and the whole-word rule), `StreamBuilder.observe_snapshot` and `StreamBuilder.render` in `backend/app/stream.py`, the sampler in `frontend/src/sampler.ts`, and the decision loop in `backend/app/controller.py`.

## Version and fingerprint

`CONTRACT_VERSION = 'v2.1'`. The fingerprint is a SHA-256 over the contract version, the constants below (including `RULES_REVISION` and `FOLLOWUP_CAP`) and the v2 system prompt (`SYSTEM_PROMPT_V2` in `backend/app/schema.py`; the vendored v1 prompt stays in `backend/app/model_schema.py`), so changing any of them changes it. It does not hash code, so a change to how the stream is built or rendered must bump `RULES_REVISION`. Print it with:

```sh
cd backend && uv run python -c "from app.contract import contract_fingerprint as f; print(f())"
```

At the time of writing (v2.1, `RULES_REVISION = 4`, `FOLLOWUP_CAP = 2`) it prints `a8d1a4ada5e271de9504aaf8511a8d78b4df1bfabbec32f0cc20fbd8812c80b1`. The revision-3 value `1f7c73ab…` (a restart still cleared the history), the v2.0 value `eb353b57…` (revision 2) and the earlier `aca7ee9f…` (revision 1) are retired; data made under them is not mixed with v2.1 data. Every trace export carries both values; generated data should record them too, and a mismatch means the data was made under a different contract.

## Constants

| Name | Value | Meaning |
|---|---|---|
| `SAMPLE_FIRST_MS` | 350 | first sample after the first edit of a burst |
| `SAMPLE_TYPING_MS` | 650 | beat between samples while edits continue |
| `SAMPLE_PAUSE_MS` | 1800 | pause sample after the last edit |
| `PROMPT_CAP_TOKENS` | 3000 | prompt cap in model tokens (v1 trained at 4,096; the rest is room for the answer) |
| `PIN_FIRST_EVENTS` | 3 | events at the start of the stream kept when the window trims |
| `RULES_REVISION` | 4 | revision of the rules below that no constant captures; 2 = prior actions kept on trim, 3 = v2.1 multi-span marks and follow-ups, 4 = a restart keeps tool events and prior actions |
| `FOLLOWUP_CAP` | 2 | most follow-up decisions in a row after a recorded mark |

The browser mirrors the three sampling constants in `frontend/src/sampler.ts`; the two copies must stay equal.

## The sampling clock (browser)

The page never sends per keystroke. It samples the whole text area and sends the full current text each time, never a diff. Each post carries the text, the editor revision, the `typing` flag and the undo suppressions.

Exact phase rules, which the plan 2 simulator copies:

1. A burst starts with an edit made while no tick is scheduled. That edit schedules the first tick 350 ms later.
2. Each tick schedules the next tick 650 ms after itself, so ticks fall on a fixed beat measured from the burst's first edit (+350, +1000, +1650, ...), not from the latest edit.
3. A tick sends `typing: true` only if there was at least one edit since the last send. Otherwise it sends nothing and the beat continues.
4. Every edit pushes the pause timer to 1800 ms after that edit. When it fires, the ticks stop, `typing: false` is sent, and the burst ends. The pause sample is always sent, even if the text is identical to the last sample (for example after a delete that restored it).
5. The next edit starts a new burst at rule 1.

Since 650 ms is less than 1800 ms, the last edit of a burst is always carried by a tick before the pause sample, so the pause sample's text equals the last tick's text.

User edits, undo and redo count as edits. An assistant-made edit is not typing and keeps one immediate post. After the editor applies a mark it posts the current state only when the writer is not mid-burst, so nothing is sent off the clock while typing. Posts go out one at a time in order; if the server is slow, later samples wait in the page and arrive late.

## Snapshot to event (server)

Each accepted post is one snapshot, and `StreamBuilder.observe_snapshot(text, typing, at)` turns it into at most one stream event (plus, at a pause, the `paused` event). A post identical to the current state is ignored entirely.

- **Whole words only.** For a `typing: true` sample the unfinished last word is cut: everything after the last whitespace character is dropped and trailing whitespace stripped (`whole_words`). Any whitespace (space, newline, tab) is a word boundary, and a character is never split. Text ending in whitespace is kept whole. The `typing: false` sample is taken whole, so the pause brings in the last word.
- **A held-back shrink waits.** If, after the cut, a typing sample is a strict prefix of what the stream already holds, it is ignored until the next extending sample or the pause.
- **Appended words** (the new text extends the stream at a word boundary) become one `user` event, `state=active`, `revised=false`, holding the new words stripped of surrounding whitespace. Chunk size is whatever was typed in one sampling window, usually 1 to 6 words; a large paste is one chunk.
- **A change to the latest chunk** (including a backspace that shortens it, or continuing a word that already reached the stream) becomes one `revised=true` event carrying the full replacement text of that chunk.
- **An edit before the latest chunk** restarts the stream: the full current text becomes event 0, and the assistant's history is carried over (`RULES_REVISION = 4`): the tool events (lookup results, failures) follow event 0 in their original order with the same `tool_id`, text and status and a gap of 0 ms, and the prior actions are re-attached where they stay causal (a mark, delegate or respond after event 0; an integrate after the tool event named by its `source`, or after event 0 if that event is gone; a skip after the last carried tool event), in their original order. A mark keeps only the `spans` entries that still get an occurrence of the new text by the same rule the app uses (`assign_occurrences`: the earliest free occurrence, with the ranges of earlier carried marks taken); a mark with no entry left is dropped. The restart counter and the follow-up reset are unchanged. The controller publishes a `stream-restarted` audit event. Deleting everything (or leaving only whitespace) is a restart to an empty stream that carries nothing (a fresh slate).
- **Pause.** A `typing: false` sample appends one `paused` event (empty text) if the stream has events and is not already paused. A second pause sample with nothing new adds nothing.
- **Times.** Each event's `t_ms` in the rendered stream is milliseconds since the previous event (0 for the first), taken from the backend clock when the snapshot is received and never negative. The controller reads the clock once per snapshot, rounded to the millisecond (`round(clock*1000)/1000`), and uses that one value both as the snapshot's `at` and as its trace `t_ms`; tool results are stamped the same way. Words brought in by the pause sample are stamped with the time of the last sample that changed the text; the `paused` event is stamped with the pause sample's own `at`. When `at` is given, the builder never reads its own clock, so a replay with `at = t_ms / 1000` gives the same gaps. So the `paused` event's `t_ms` is the quiet time since the last change sample: 1800 ms minus the gap between the last edit and the tick that carried it, i.e. between about 1150 and 1800 ms.

## Decisions: triggers and the single pending slot

A decision is requested when a snapshot appends a stream event (a chunk, a revision or a pause), when a snapshot clears the box (a restart to an empty stream; the decision makes no model call and says "Nothing to read yet"), when a lookup result arrives (ready or failed), and when the page switches to Live. There is no decision timer. A snapshot that appends nothing (an unchanged sample, a held-back partial word) triggers nothing.

Requests go into one pending slot. While a decision runs, new events only update the stream and set the slot; when the decision finishes, if the slot is set, exactly one more decision runs on the latest stream. Requests are never queued and never two in flight (a Step started while paused also counts). So decision points are a subset of event boundaries, with skip-aheads set by model latency, plus every pause and tool result whose decision is not overtaken.

An empty or whitespace-only box makes no model call ("Nothing to read yet"); text with no complete word yet gives "Waiting for a complete word". When the result comes back, any action other than `mark` is blocked as stale ("State changed while the model was working") if the text moved while the model worked; a `mark` is re-found in the current text and applied if its span is still there. `respond` and `integrate` wait for a typing pause. The Fixture source does not read the stream and decides on every input change.

## Multi-span marks and prior actions (v2.1)

A mark action is `{"action": "mark", "kind": <str>, "spans": [<exact text>, ...], "style": "highlight"}`: one action marks every currently visible unmarked target, listed in text order, at most 8 spans, each non-empty. The parser also accepts the v1 single `span` and treats it as a one-item list. Each entry marks the next unmarked occurrence of that string, so a string may appear as many times as it has unmarked occurrences. The app applies the spans that are valid and drops the rest with a reason (not in the text, already marked, or overlapping a range that is taken: listing `March` and `March 3rd` on `March 3rd` marks only the first). Training and eval labels must be fully valid; the dropping is app-only.

**One prior-action line per mark decision (D5).** A decision with several spans gives several editor effects. When the last of them is acknowledged (or dropped by a revision, a mode change or a restore), the decision settles once: the spans the editor accepted are recorded as one `<assistant_action>` line, in order of the action's list, with `spans` holding only the applied ones. A decision with at least one applied span is `executed` (dropped reasons are appended to its reason); one with none records nothing and is `blocked`. The pending bookkeeping is part of the saved session (`pending_marks`), so a restart after a partial acknowledgement still records the spans that were applied. Acknowledgements may arrive in any order and decisions may interleave: each decision records its own line when its own last effect settles.

## Prompt versions

The runtime setting `PROMPT_VERSION` (env `TINKER_PROMPT_VERSION`, default `v1`; unknown values fail at startup) selects what the live app sends. `v1` is the friend's checkpoint's prompt (`model_schema.py`, unchanged): prior marks render as one single-`span` line per span, keys in the order action, kind, span, style, and no follow-ups are requested. `v2` is our own prompt (`SYSTEM_PROMPT_V2`) describing `spans` and the mark-every-visible-target rule: prior marks render as one `spans` line, keys in the order action, kind, spans, style. `build_messages(..., version)` and `StreamBuilder.render(..., version=)` take the version; the v1 baseline is always scored with `v1`. Swapping in a v2 checkpoint (trained on v2 prompts; `train_sft` records `prompt_version: v2` in its `run.json`) requires `TINKER_PROMPT_VERSION=v2`; the server prints one startup line naming the version and whether follow-ups are on (for example `prompt version v1; follow-ups off`). `run_eval` has no default: `--prompt-version` is always given.

## Follow-up decisions (D6)

After a mark decision records a prior action (at least one applied span) and the prompt version is `v2`, the controller requests exactly one more decision on the unchanged stream (the new prior-action line is the only difference in the prompt), through the same single pending slot as every other trigger. The follow-up gives the model a look at what is left ("when the last prior action is a mark, mark leftovers or answer idle"). At most `FOLLOWUP_CAP` (2) follow-ups in a row: `Controller.followups_left` holds the remaining count, decremented when one is requested and reset to the cap on any new input snapshot (a stream restart is one), any tool result, and when a session is restored (it is not saved: a new process starts at the cap). No follow-up after a delegate, integrate, skip or respond, after a mark that recorded nothing, with `v1`, or while paused (a manual Step is one decision). A follow-up whose text moved while the model worked follows the ordinary stale rule: a mark is re-found in the current text, any other action is blocked.

A restart now carries the stream's prior lines, so a mark the editor still holds stays visible to the model. The re-mark path remains for a span whose carried line was filtered out or lost (for example a session saved before revision 4) while the editor's mark survives: a model span that lands exactly on an existing editor mark (no free occurrence left) and that the stream's prior lines do not already show is recorded as marked: it joins the decision's one prior-action line without an effect. A decision whose spans were all already marked is `executed` with reason `Already marked` and asks for no follow-up; a mix records one line with all its spans after the new ones are acknowledged. The generator records the same re-mark, so live and generated streams agree. Spans marked at other ranges, or overlapping, are dropped with reasons as before.

The dataset generator (plan 3, Task 5) mirrors this: in v2 data a mark decision that applies at least one span gets exactly one follow-up decision point on the unchanged stream at finish time (the trigger label is `followup`), under the same cap and resets, and it never counts as a dry point. Because the follow-up is an ordinary decision on a stream whose only change is the recorded prior action, replay needs no new op: the existing `action` op orders the line, and `backend/tests/test_trace.py` replays a v2 session with a multi-span mark, a follow-up and a restore byte for byte.

## Context window and cap

The prompt is the system prompt, then the rendered stream: events in order, each followed by any `<assistant_action>` lines recorded after it, then `<current_text>` and `<PREDICT_THIS_ACTION>`. The format is the vendored `backend/app/model_schema.py`, unchanged; `stream._render` builds it from that file's pieces and is byte-equal to its `render_stream` whenever no event is dropped.

A prior action (any non-idle action the assistant took) attaches after the latest stream event at the moment it is recorded: when the action executes (a delegate, an integrate card, a skip, a respond card), except a mark, which is recorded when the last editor acknowledgement of its decision settles it (see multi-span marks). The simulator copies this timing. A restart carries the prior actions with the tool events (see the restart rule above).

If the prompt exceeds 3,000 tokens (counted with the model's tokenizer; the first render is bounded at 8 characters per token, then shrunk in proportion until the token count fits), events are dropped one at a time: the oldest event after the first 3 goes first, so the first 3 (normally the instruction) stay pinned and the most recent events stay. Only when nothing else is left do the pinned events go too, oldest first. `<current_text>` is always the full document, whatever was dropped. Prior actions are never dropped (`RULES_REVISION = 2`): an `<assistant_action>` line whose event was dropped is printed after the nearest kept event below its index, keeping its original `after=N`. Dropped events always form one gap (between the pinned and the recent events, or at the start once the pinned events go too), so those lines land where the gap is; with no kept event below them they come first, before the first event or, with no events left, before `<current_text>`. If the current text alone cannot fit, the decision fails visibly with no paid call. A trimmed decision says so in its reason and publishes a `stream-truncated` audit event.

## Trace export

`GET /api/sessions/{sid}/trace` returns `contract_version`, `fingerprint`, `session_id`, `snapshots` (every accepted input post in order: `t_ms`, full `text`, `typing`), `ops` and `points` (every decision in order: `index`, `event_id`, the exact rendered `stream_text` the model saw, `selected_action`, `action`, `scores`, `outcome`, `reason`). Decisions that made no model call have an empty `stream_text`.

`ops` is every change to the stream, in event order, each with its `event_id` (the session event log id):

| `op` | Fields | Replay |
|---|---|---|
| `snapshot` | `t_ms`, `text`, `typing` | `observe_snapshot(text, typing, at=t_ms/1000)` |
| `tool` | `t_ms`, `tool_id`, `text`, `status` | `add_tool_result(tool_id, text, status, at=t_ms/1000)` |
| `action` | `action` (model format) | `record_action(action)` |
| `restore` | `t_ms` | `resume(t_ms/1000)` |

A point's `event_id` is the last session event before its prompt was rendered (the decision re-reads the snapshot after preparing the transport, and nothing is awaited between that and the render). Replaying, into a fresh `StreamBuilder`, every op with `event_id` at most the point's and rendering with the same cap gives that point's `stream_text` byte for byte; `backend/tests/test_trace.py` checks this for a session with an applied mark, a ready lookup, a restart and a restore, and (prompt `v2`) for one with a multi-span mark, a follow-up and a restore, and for one with a multi-span mark, a lookup result and an early edit (a restart that carries both).

A `t_ms` is milliseconds on the backend's monotonic clock (`time.monotonic`, since the machine booted), not wall-clock time. Only differences are meaningful. A backend restart is not visible in the times (the monotonic clock keeps rising across a process restart on the same boot); it is the `restore` op. On restore the stream resumes at the restore time, so the next gap is measured from it, and the time of the last text change before the restore is forgotten (a pause right after a restore therefore carries no quiet time). Any lookup that was pending at the restart fails, as a `tool` op with `status=lookup_failed`.

## How plan 2 uses this

The typing simulator produces timed keystrokes, applies the sampling clock above exactly (rules 1 to 5), and feeds each sample to the same `StreamBuilder.observe_snapshot` with `at` set to the simulated time, rounded to the millisecond as the app does; tool results go through `add_tool_result(..., at=...)` and prior actions through `record_action` at the moments described above. A recorded trace is replayed from its `ops` as in the table above. It simulates model latency with the single pending slot, so decision points land on a subset of events with natural skip-aheads, plus pauses and tool results. Prompts are rendered with the same `render` and cap. A byte-equality test (needs the simulator) will check that a recorded trace replayed through the simulator's path gives the same `stream_text` as the app.

## Live check (2026-11-15)

One typing run on the trained checkpoint (v1, the friend's LoRA of Qwen3.6-35B-A3B), backend on port 8012 and frontend on 5182, default database. Playwright chose "Trained checkpoint", clicked Live and typed `underline the dates. The launch is March 3rd, then um we ship June 12 for sure.` at 100 ms per key (8.4 s of typing), then waited for the pause and for the decisions to settle.

- The page sent 14 typing samples on the 650 ms beat and one pause sample 1.2 s after the last tick. The stream got 13 chunks (`underline`, `the`, `dates.`, `The`, `launch`, `is March`, `3rd,`, `then`, `um we`, `ship`, `June 12`, `for`, `sure.`) and one `paused` event with `t_ms` 1216.
- Decisions: 3 in all. None was blocked as stale.

| # | Stream it saw | Chosen | idle | mark | Outcome |
|---|---|---|---|---|---|
| 0 | none (box empty when Live was clicked) | idle | | | executed, "Nothing to read yet", no model call |
| 1 | through `June 12` (event 10) | mark `June 12` (date) | 0.469 | 0.531 | executed; the text had moved on by the time it returned, so the span was re-found and the mark applied |
| 2 | through the `paused` event (13) | idle | 0.940 | 0.060 | executed |

- Marks that landed: `June 12` only. `March 3rd` was never marked: no decision ran while it was the latest text (see below), and at the pause sweep the model gave `mark` 6%.
- Spend: the ledger's committed total rose by $0.00136 (3 paid requests).

Against the Phase 0 baseline ([findings](2026-11-15-phase0-findings.md)): there, about 90% of decisions were dropped as stale because the writer kept typing, and a date typed mid-sentence often lost to `idle`. Here 0 of 2 model decisions were dropped, and the one decision that saw a date as the latest text marked it. This is a single cold-start run (n=1), not comparable to the baseline: decision 1 survived only because marks bypass the stale rule (they are re-found in the current text), and the cold start left almost no decisions during typing. The first model decision was slow because it included the transport's cold start (the trained client is prepared on first use): it started after the first chunk, saw the stream only up to `June 12`, and took about 14 s, finishing after the pause. So decisions during typing were barely exercised, and `March 3rd` was never the latest event at a decision; the second decision took about 2 s. During the cold start the backend also stalled for roughly 1.5 to 2 s, which bunched three samples (events 8 to 10 are 2,066, 9 and 6 ms apart); the stream's times come from the backend's receipt clock, so a stalled backend distorts them. The missed `March 3rd` at the pause is the model weakness already listed in the Phase 0 findings (an earlier target loses to `idle` at the sweep), which the v2 data's "mark every remaining target" examples address. A warm run would show the steady cadence better. Since this run the tinker imports run off the event loop and a tinker session warms the trained client up in the background when it is created or restored, so neither the stall nor the cold start should recur; this has not been re-measured live.
