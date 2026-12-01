# Teaching a small model when to speak

*Notes from building an interaction model: a fine-tuned model that watches you type and decides, moment by
moment, whether to say anything at all.*

---

Most writing assistants wait for you to ask. You type, you stop, you press a button, and an answer appears.
I wanted something closer to a person sitting next to you while you write: someone who mostly stays quiet,
but looks something up when you wonder about it out loud, annotates your filler words when you ask, and
reacts ("oh no, I'm so sorry") when you write something that deserves a reaction.

The hard part isn't generating text. It's **timing**. The model has to decide, many times a minute, whether
*this* moment is the one to act, and most of the time the right answer is to do nothing.

This repo is that experiment: a model, a training pipeline, and a small app to try it in.

## The setup

The project is split in two, on purpose:

- **The interaction model** decides *when* to act and *what kind* of action to take. It's
  `Qwen/Qwen3.6-35B-A3B` with a LoRA adapter trained on [Tinker](https://thinkingmachines.ai/tinker/). It's
  called constantly, so it has to be cheap per call and comfortable staying idle.
- **The agent** does the slow work, like answering a lookup. Its answer is fed back to the interaction model,
  which decides when (and whether) to surface it.

## What the model sees

The browser never sends keystrokes. It samples the whole text box on a fixed clock: 350 ms after you start
typing, every 650 ms while you type, and once more 1.8 s after you stop. The backend turns those samples into
a stream of events: new words, revisions, pauses, lookup results, and the model's own earlier actions.

```text
<stream_event index=0 t+0ms source=user state=active revised=false>
writing up the kids' homeschool unit on oceans this week. need which ocean the sargasso sea is in ...
</stream_event>
<assistant_action after=0>{"action": "delegate", "task": "find which ocean the Sargasso Sea is in", "id": "lookup_0"}</assistant_action>
<stream_event index=1 t+0ms source=tool state=active revised=false tool_id=lookup_0>
The Sargasso Sea is in the North Atlantic Ocean and is the only sea with no land boundary.
</stream_event>
...
<stream_event index=6 t+1701ms source=user state=paused revised=false>
</stream_event>
<current_text> ... </current_text>
<PREDICT_THIS_ACTION>
```

At every decision point the model outputs exactly one action, as JSON.

## What it can do

| Action | Example | When |
|---|---|---|
| idle | `{"action": "idle"}` | almost always |
| annotate | `{"action": "mark", "kind": "filler", "spans": ["um"], "style": "highlight"}` | after an instruction like "underline filler words" |
| lookup | `{"action": "delegate", "task": "find which ocean the Sargasso Sea is in"}` | you want something findable |
| skip | `{"action": "skip", "source": "lookup_0", "reason": "user answered it"}` | a lookup is no longer needed |
| speak | `{"action": "respond", "source": "lookup_0", "text": "it's in the north atlantic"}` | a result is ready and you paused |
| backchannel | `{"action": "backchannel", "emotion": "sadness", "level": 3, "text": "oh, I'm so sorry"}` | you wrote something that clearly deserves a reaction |

Inside the JSON, three actions keep the names the model was trained with: annotate is `mark`, lookup is
`delegate` and speak is `respond`.

To pick an action, the app scores the six action names (that's the side panel in the app), then has the model
write out the JSON for the winner. Details are in [How it works](docs/how-it-works.md).

## Making the data

There's no dataset of "the right moment to interrupt someone", so I made one.

1. **Scenarios.** Each scenario describes a typing session: what the person writes, any request or
   instruction, and the lookup results that will arrive. For reactions, the texts come from public
   sources of short personal stories, jokes and two-sentence horror.
2. **Simulated typing.** A typing simulator writes each scenario like a person would: about 83 wpm, with
   pauses, typos and revisions, calibrated against real typing traces, and sampled on the same clock as the
   browser.
3. **Labels.** Claude labels the interesting moments, reading only the rules and the stream (never the
   scenario). Every label is checked automatically: the right source ids, no speaking while the thought is still
   being typed, annotations that point at text that actually exists.

Reactions needed the most care. A level scale anchored per emotion ("got $10" is a 1, "did really well on a
test" a 2, "landed the job" a 3), with only levels 2 and 3 worth reacting to. When more than one emotion fits,
there's a fixed priority order: fear, then disgust, anger, sadness, joy, surprise.

## How it went

Each checkpoint builds on the last:

| Checkpoint | What it learned |
|---|---|
| sft_2000 | the first version: idle, annotations and lookups |
| sft_v3b | cleaner actions, and speaking in its own words (one or two sentences) |
| sft_v4 | reactions (backchannels) |
| **sft_v41** (current) | the same, retrained on relabeled data, with more annotation examples |

The first reaction model, sft_v4, looked bad on paper: it agreed with the labeled emotion only 82% of the time.
But reading through the errors, most weren't model mistakes. Is a cockroach in your apartment *fear* or
*disgust*? Is "my wife cheated" *sadness* or *anger*? The labels themselves were inconsistent. So instead of
adding more data, I wrote clearer rules for ambiguous cases, relabeled about 200 points, filled gaps in the data,
and gave each eval example the full set of emotions a reasonable person might pick.

Results for sft_v41 on held-out synthetic points:

| | sft_v4 | sft_v41 |
|---|---|---|
| reacts when it should | 0.84 | **0.87** |
| picks the labeled emotion | 0.84 | **0.88** |
| picks an acceptable emotion | 0.97 | 0.97 |
| picks the right level | 0.86 | **0.89** |
| reacts when it shouldn't | **0.06** | 0.12 |
| annotate recall / precision | 0.78 / 0.78 | **0.93 / 0.92** |

Lookups, speaking and skips held steady or improved. The catch is the second-to-last row: the new model is
more eager, and sometimes reacts mid-sentence before the thought is finished. That's the next thing to fix,
either with a stricter threshold for reacting or with preference training (DPO) on exactly those moments.

These are synthetic validation points, not measurements on real users.

## Try it yourself

You'll need Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20.19+ or 22, and npm.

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

Open [localhost:5173](http://localhost:5173), switch to **Live**, and type. The page always runs the trained
checkpoint, so it needs a `.env` (below).

What the model says appears in the box **above** where you type. It says one thing at a time: each new thing it
says replaces the one before. **Live** decides automatically as you type, **Pause** stops it, and **Step**
(while paused) makes exactly one decision. The side panel shows how the model scored each action.

### Configuring the trained model

Copy `.env.example` to `.env` at the repository root (never commit it):

| Variable | Value |
|---|---|
| `TINKER_API_KEY` | your Tinker key |
| `TINKER_PROMPT_VERSION` | `v4` for sft_v41 (`v3` for sft_v3b) |
| `TINKER_SAMPLER_PATH` | `tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final` (sft_v41) |
| `TINKER_BASE_MODEL` | `Qwen/Qwen3.6-35B-A3B` |
| `ANSWER_MODEL` | the model that answers lookups (default `Qwen/Qwen3.6-35B-A3B`) |
| `INFERENCE_BACKEND` | `tinker` (default) or `modal` (faster; see [serving/README.md](serving/README.md)) |
| `MODAL_URL`, `MODAL_KEY`, `MODAL_SECRET` | only for `INFERENCE_BACKEND=modal` |

The weights live on Tinker, not in this repo, so you need access to the Tinker project that owns them. Keys
never reach the browser. On Tinker a decision takes about 2.5 s; on a Modal server (the same model, merged and
served with SGLang) it's a few hundred milliseconds once warm.

### Tests

```sh
cd backend && uv run pytest -q             # ~870 tests, all mocked: no paid calls
cd frontend && npm test -- --run && npm run build
cd frontend && npx playwright install chromium && npm run test:e2e   # runs the server with MODEL_SOURCE=fixture (no keys)
```

### Where things are

| Path | What it is |
|---|---|
| `backend/app/` | the app: stream builder, controller, policy, transports |
| `backend/app/synth/` | data generation, labeling, dataset builds, training, evaluation |
| `frontend/src/` | the page (React + CodeMirror) |
| `serving/` | Modal serving: merge a Tinker checkpoint and serve it with SGLang |
| `data/synth/` | scripts for each data and training run (the datasets themselves aren't in git) |
| `docs/` | [how it works](docs/how-it-works.md), [training notes](docs/training.md), and older design docs |
