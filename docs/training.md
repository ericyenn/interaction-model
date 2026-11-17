# Training and evaluation

The active implementation is `backend/app/synth/`. Install its pinned environment with `cd backend && uv sync --group dev`. The frontend has its own npm environment. The previous independent root-level training scripts and requirements file are retired.

## Completed SFT run

Run `sft_2000` completed on November 17, 2026, starting a fresh LoRA adapter from `Qwen/Qwen3.6-35B-A3B`, without loading an earlier SFT checkpoint. Settings: 2 epochs, rank 32, learning rate 0.0003 with linear decay, batch size 32, maximum length 4096, seed 0. Multi-turn general examples expand to 3,159 supervised examples; the trainer uses 98 full batches per epoch, for 196 optimizer steps.

The training file has 3,000 rows: 2,000 interaction decisions (1,163 idle and 837 non-idle) plus 1,000 general examples from the cached `HuggingFaceH4/no_robots` training split. The interaction data merges the pilot and full runs under the same teacher rules. Three reviewed full-run labels were corrected before the merge. Idle sampling removes whole training examples; the stream inside every retained example stays intact. The final selection restores 326 train-split idle rows from the balanced build, using the existing seeded hash ordering and preserving the long-document cap. The general examples use the existing seeded shuffle. See the local `data/synth/prepared/build_report.json` for selection details.

Validation is 852 synthetic points from 143 held-out sessions, with no shared train/validation sessions. This same set supplies epoch-end loss and can be used by the behavioral evaluator; it is not a separate final test set. Validation NLL was 0.0326132 after epoch one and 0.0311446 after epoch two. No pre-training baseline loss or behavioral accuracy was measured. Real traces were not trained on; independent real-trace test construction belongs to the partner and is currently paused here.

## Checkpoints

Base model: `Qwen/Qwen3.6-35B-A3B`. Prompt version: **v2**.

Sampler (inference/evaluation):

```text
tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/sampler_weights/final
```

Training state (initialize further training such as DPO):

```text
tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/weights/final
```

Paths identify remote checkpoints; this repository does not contain the weights. Another user needs Tinker access to the owning project and their own credentials. A sampler checkpoint cannot initialize training. The local run record is `data/synth/runs/sft_2000/run.json`.

## Local configuration

Copy `.env.example` to `.env` at the repository root. Set your own `TINKER_API_KEY`, the sampler path above, `TINKER_BASE_MODEL=Qwen/Qwen3.6-35B-A3B`, and `TINKER_PROMPT_VERSION=v2`. The backend and training script read this root file. Git ignores real `.env` files. No local credential changes are required by the repository cleanup.

## Commands

These commands run from **backend/** and use the existing prepared local datasets. `data/` is ignored, so a new clone needs those files separately. Do not regenerate or relabel data merely to make missing files appear.

Estimate training without a paid run:

```sh
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_train.jsonl \
  --eval ../data/synth/sft_eval.jsonl \
  --estimate-only
```

The completed run used the following full training command. Running it again is a paid operation; the trainer resumes when the log directory has a compatible checkpoint. Use a new log directory for a deliberate fresh run.

```sh
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_train.jsonl \
  --eval ../data/synth/sft_eval.jsonl \
  --log_path ../data/synth/runs/sft_2000 \
  --model Qwen/Qwen3.6-35B-A3B \
  --epochs 2 --rank 32 --lr 0.0003 --batch_size 32 \
  --max_length 4096 --seed 0 --save_every 40
```

Plan behavioral validation without model calls:

```sh
uv run python -m app.synth.run_eval \
  --eval ../data/synth/sft_eval_rows.jsonl \
  --sampler 'tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/sampler_weights/final' \
  --prompt-version v2 \
  --out ../data/synth/runs/sft_2000/behavioral_validation.json \
  --list
```

`app.synth.build sft` builds chat-format files and defaults to approximately half idle among interaction points. That default does not reproduce the final 2,000-point selection above. `app.synth.train.eval_sft` remains a separate action-only reference evaluator; `app.synth.run_eval` is the primary evaluator for action and mark-location scoring. The `app.probe_trained` access probe uses the legacy v1 prompt; it is not a v2 model-quality evaluation.
