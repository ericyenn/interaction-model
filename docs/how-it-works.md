# How it works

This is the current system: prompt version **v3** and the **sft_v3b** checkpoint. Where this doc and the code
disagree, the code wins. The key files are named in each section.

## 1. The idea

A writing assistant usually waits for you to ask, then answers. An *interaction model* instead watches the text
as you type and makes one small decision at every moment: *do nothing*, or *act now*. By design,
the model is split in two:

- The **interaction model** (our fine-tuned Qwen) only decides **when** to act and **what kind** of action. It
  is called many times a minute, so it must be fast and must mostly stay idle.
- The **agent** does the actual work, like finding a fact. Its answer is fed back into the interaction model's
  stream, and the interaction model decides when to surface it.

## 2. What the model sees: the event stream

The browser never sends keystrokes. It **samples the whole text box** on a fixed clock: 350 ms after you start
typing, every 650 ms while you type, and once 1.8 s after you stop (`frontend/src/sampler.ts`). The backend
(`backend/app/stream.py`, `StreamBuilder`) turns those samples into events:

- new whole words become a **chunk** (an unfinished last word waits for the next sample)
- an edit to the latest chunk becomes a **revised** chunk (`revised=true`)
- an edit further back **restarts** the stream from the full text
- stopping adds a **paused** event, which carries the quiet time
- a lookup result becomes a **tool** event (`source=tool tool_id=lookup_N`)
- the model's own earlier non-idle actions are shown as `<assistant_action after=N>` lines

A real example from the held-out eval set (`t+` is the time since the previous event):

```text
<stream_event index=0 t+0ms source=user state=active revised=false>
writing up the kids' homeschool unit on oceans this week. need which ocean the sargasso sea is in for the map activity. it's he one with no coastline so it should be fun to draw. i'll print
</stream_event>
<assistant_action after=0>{"action": "delegate", "task": "find which ocean the Sargasso Sea is in", "id": "lookup_0"}</assistant_action>
<stream_event index=1 t+0ms source=tool state=active revised=false tool_id=lookup_0>
The Sargasso Sea is in the North Atlantic Ocean and is the only sea with no land boundary.
</stream_event>
<stream_event index=2 t+1300ms source=user state=active revised=true>
... it's the one with no coastline ... i'll print blank
</stream_event>
<stream_event index=3 t+1950ms source=user state=active revised=false>
world
</stream_event>
...
<stream_event index=6 t+1701ms source=user state=paused revised=false>

</stream_event>
<current_text>
writing up the kids' homeschool unit ... i'll print blank world maps tomorrow
</current_text>
<PREDICT_THIS_ACTION>
```

The correct action here is
`{"action": "respond", "source": "lookup_0", "text": "the sargasso sea is in the north atlantic, and yep, it's the only sea with no land boundary"}`:
the user has paused and the result is ready.

The prompt is the v3 system prompt (`SYSTEM_PROMPT_V3` in `backend/app/schema.py`, which also holds the rules)
plus this stream. It is capped at 3,000 tokens; past that, the oldest events after the first three are dropped,
but the current text and all prior actions are always kept. The contract's details (clock, chunking, restarts)
are in [input-contract-v2.md](input-contract-v2.md); v3 changed only the actions and the tool events.

## 3. What the model can do: five actions

| Action | JSON | When |
|---|---|---|
| idle | `{"action": "idle"}` | most of the time |
| mark | `{"action": "mark", "kind": "filler", "spans": ["um", "basically"], "style": "highlight"}` | only after an instruction like "underline filler words", for every visible target |
| delegate | `{"action": "delegate", "task": "find which ocean the Sargasso Sea is in"}` | as soon as the user wants something findable, from you (not a question to someone else, a quote, or a rhetorical question) |
| skip | `{"action": "skip", "source": "lookup_0", "reason": "user answered it"}` | a delegate is no longer needed (answered, deleted, moved on) |
| respond | `{"action": "respond", "source": "lookup_0", "text": "<1–2 sentence reply>"}` | a result is ready and the user paused, or **while typing** if they're writing something the result contradicts |

Each delegate gets the next id (`lookup_0`, `lookup_1`, …). Skip and respond name the delegate they close.
Failed lookups are never shown to the model: it simply never sees a result for that id. Priority when several
apply: skip > respond > delegate > mark > idle.

v1 and v2 (older checkpoints) also had an `integrate` action, and their delegate looked like
`{"tool": "lookup", "args": {"query": ...}}`. The app still supports them via `TINKER_PROMPT_VERSION`.

## 4. How one decision is made

`backend/app/trained_policy.py` (`TrainedPolicy.decide`):

1. Render the prompt and prefill the assistant turn with `{"action": "`.
2. **Score** the action names: the log-probability of each name's first token at that position (shown in the
   side panel as percentages; these are relative preferences, not calibrated confidence).
3. **In parallel**, greedily **generate** the whole JSON. If it starts with the top-scored name, it is the
   action: one round trip. Otherwise, generate again with the winning name forced.
4. Parse and map it onto an editor action (`backend/app/action_map.py`). A mark's quoted spans become text
   offsets. A respond or skip that forgot `source` while exactly one lookup is open gets that one.

The **transport** that does the scoring and generation is either Tinker (`TrainedTransport`) or our Modal server
(`backend/app/modal_transport.py`, `ModalTransport`), chosen by `INFERENCE_BACKEND`. Both send the exact
same prompt tokens.

## 5. How the app runs decisions and lookups

`backend/app/controller.py`:

- **One decision at a time, with no timer.** A new stream event or a lookup result asks for a decision. Events that
  arrive meanwhile fold into one follow-up decision on the latest stream.
- **Delegate:** starts a background lookup with the **answer agent** (`backend/app/agent.py`). That's the base
  Qwen model on Tinker with the instruction to answer in one sentence or say "not found". Up to 3 lookups can be
  in flight. A duplicate task is blocked. "not found" or an error is dropped silently (no stream event), as the
  model was trained.
- **Result:** enters the stream as a tool event with just the answer sentence, and triggers a decision.
- **Skip:** closes a lookup. If its answer arrives later, it is dropped.
- **Respond:** needs a ready result. It shows in the box above the editor (labeled **Speak**; the page calls respond *speak*), replacing whatever the model said before, and it is allowed while typing.
- **Typing during a decision:** delegate, skip and respond still apply (decisions take time). A mark is re-placed
  on the current text.
- **Follow-ups:** after a mark, or after a skip or respond while another lookup is still open, the model is asked
  once more on the same stream, as in training.

Every session is saved to a local SQLite database. `GET /api/sessions/<id>/trace` exports it: every sample, and
every decision with the exact stream the model saw. This is the raw material for later preference (DPO) data.

## 6. Serving: Tinker or Modal

- **Tinker** (default): no setup beyond a key. About 2.5 s per decision, because Tinker is built for training
  workloads, not low-latency serving.
- **Modal**: the LoRA is merged into the base model once (`serving/modal_prepare.py`, tinker-cookbook's
  merge) and served with SGLang on 2×A100 (`serving/modal_serve.py`). SGLang caches the shared start of the
  prompt, so each decision only processes the newest words. The parity eval matched Tinker on 240/242
  held-out points. See [serving/README.md](../serving/README.md).

Training always happens on Tinker. A new checkpoint is merged and redeployed to Modal.
