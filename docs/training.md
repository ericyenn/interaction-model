# Training and evaluation

Everything runs from `backend/` with its pinned environment (`uv sync --group dev`). The code is in
`backend/app/synth/`. The per-run scripts are in `data/synth/v3/`. The **datasets, labels and run logs are not in
git** (`data/` is ignored apart from scripts), so a fresh clone can read the pipeline but needs a data handoff
to rerun it. Training and evaluation on Tinker cost money; tests never make paid calls.

## Checkpoints

All on Tinker, base model `Qwen/Qwen3.6-35B-A3B`, LoRA rank 32.

| Run | Prompt | Started from | What changed | Sampler path (for the app / eval) |
|---|---|---|---|---|
| **sft_v3b** (current) | v3 | sft_2000 | v3 actions; respond writes its reply `text` | `tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/sampler_weights/final` |
| sft_v3 | v3 | sft_2000 | v3 actions, respond without text (superseded by v3b) | `tinker://cc7f51a6-18e9-56a6-a9b7-920a00fd77fe:train:0/sampler_weights/final` |
| sft_2000 | v2 | base | first SFT: 2,000 interaction rows (v2 actions incl. integrate) | `tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/sampler_weights/final` |

To start further training (e.g. DPO) from a checkpoint, use its `…/weights/final` path instead of
`sampler_weights` (a sampler checkpoint can't start training, and it can't be downloaded). The sft_v3b
training state is `tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final`. That's also what
`serving/modal_prepare.py` merges for Modal.

## The v3 pipeline

### 1. Scenarios

A *scenario* describes one typing session: what the user writes, any instruction or request, the scripted
lookup results (`result_text`, delay, optionally `arrive_after` some text), and factors like a deleted
request, a second request, or text that contradicts the result.

- `data/synth/v3/seeds.jsonl` has 24 handwritten seeds, one per behaviour.
- `backend/app/synth/grid.py` crosses them into a **factor grid**: 11 groups, about 480 scenarios. It also
  adapts older lookup scenarios to v3 (`adapt`, `splits`, `export`).
- The combined set is `data/synth/v3/scenarios.jsonl` (465 after removing personal-fact sessions).

### 2. Typing simulation → decision points

`app.synth.build generate` (code in `typing_sim.py` and `points.py`) types each scenario like a person:
- about 83 wpm, with pauses, typos and revisions, calibrated from 19 real typing traces
- the same 350/650/1800 ms sampling clock as the browser
- the same `StreamBuilder` as the app

Lookup results arrive on their script. The simulator executes each labeled action (a delegate gets its
`lookup_N`, a skip cancels a pending result), so later points see the consequences.

It asks for a label only at informative moments (`--ask-mode window`, `batch_labeler.select_window`):
- the first appearance of each cue
- every tool result
- follow-ups
- a few typing/pause points per open delegate
- capped at 12 points per session

### 3. Labeling (Claude as teacher)

Labels come from blind Claude labelers, one round at a time (`--step`). Each labeler reads only the rules
(`labeler.py` `TEACHER_RULES`, the same as the system prompt plus labeling detail) and the streams; it never sees
the scenario. The procedure is in [data/synth/LABELING.md](../data/synth/LABELING.md). `data/synth/check_labels.py`
validates every label, using `checks.py`: the right source ids, holds while typing, spans present.

For v3b, each respond also got its reply text:
- written per the reply rule: 1–2 sentences, under 300 characters, the user's register, only facts from the result
- checked for grounding, so every number and name must appear in the result or the user's text
- merged by `data/synth/v3/merge_replies.py`

### 4. Build the SFT files

`data/synth/v3/build_v3b.py` → `data/synth/sft_v3b_{train,eval,eval_rows}.jsonl`:
- **823 grid rows:** delegate 295, idle 236, respond 167, skip 125
- **600 replay rows:** v2-era idle and mark rows re-wrapped in the v3 prompt, so marking isn't forgotten
- **500 general chat rows:** from `HuggingFaceH4/no_robots`
- **Held-out eval:** 242 points, with sessions split by scenario and never shared with train
- **Length check:** rows over the 3,000-token prompt cap are dropped by id (`over_cap*.json`), as found by
  `check_lengths_v3b.py` with the real tokenizer

### 5. Train (Tinker)

`data/synth/v3/presft_v3b.sh` runs the free checks: the tests, prompt lengths, and the exact cost estimate. Then
`sft_v3b.sh` trains with `app.synth.train.train_sft`:
- starts from sft_2000 (`--init_from`)
- 2 epochs, LR 1e-4, batch 32, max length 4096, seed 0
- logs to `data/synth/runs/sft_v3b`
- cost about $5.40
- resumable from its last checkpoint

### 6. Evaluate

`data/synth/v3/eval_v3b.sh` runs `app.synth.run_eval` on two held-out sets: the 242 v3 points and 189
mark/idle points. `report_v3b.py` then writes `runs/sft_v3b/report.md`. `eval_v3b_modal.sh` does the same
against the Modal server (`--backend modal`) as a parity check. The scorer is `score.py`: per-action
correctness, source accuracy, holds, premature responds, reply grounding, and mark span recall and precision.

## Results (held-out, synthetic)

| | sft_v3 | sft_v3b (Tinker) | sft_v3b (Modal) |
|---|---|---|---|
| delegate (n=71) | 70 | 71 | 71 |
| respond (n=43) | 42 | 39 | 39 |
| skip (n=28) | 27 | 27 | 27 |
| idle (n=100) | 77 | 76 | 78 |
| hold while typing / premature respond | 0.90 / 0 | 0.90 / 0 | 0.90 / 0 |
| mark recall / precision (mark set) | 0.82 / 0.84 | 0.83 / 0.85 | 0.81 / 0.83 |
| reply grounded | – | 0.82 | 0.82 |

The weak spots:
- **Interrupts:** a respond while typing, on a contradiction. v3b is a bit more cautious than v3 here.
- **Idle over-triggering:** about 20 of 100 idle points get a respond or delegate.

These are synthetic validation points, not real-user accuracy. Real-trace test construction is paused.

## Older material

- sft_2000 (v2) was built from `data/synth/{pilot,full}` with `app.synth.build sft` plus a custom idle
  selection. Its files are `data/synth/sft_{train,eval}.jsonl`.
- Designs and plans for each stage are in [docs/history/](history/). They describe their own time, not
  necessarily the current code.
