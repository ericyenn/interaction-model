# Tiny interaction model: SFT stage

Recreating https://www.rajan.sh/tiny-interaction-models incrementally. This stage is LoRA SFT
on Qwen3.6-35B-A3B via Tinker (Qwen3-30B-A3B, used in the post, is no longer offered). DPO / preference tuning comes later.

## Results (SFT, action-type accuracy)

| eval set                       | base | SFT   |
|--------------------------------|------|-------|
| normal (292 decision points)   | 71%  | 99.7% |
| hard (525, never trained on)   | 56%  | 94%   |

Logs, training metrics, config and per-example predictions are in `results/`.

## Setup
Needs Python 3.13 and a Tinker API key (https://thinkingmachines.ai/tinker).

    python3.13 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env             # then fill in TINKER_API_KEY (loaded automatically)

## Use the trained SFT checkpoint (no training needed)
The final SFT adapter is published on Tinker. Anyone with a Tinker key can sample it (billed to their own account):

    python eval_sft.py --model_path tinker://f5a2363d-b90b-594d-b99e-f133aacac172:train:0/sampler_weights/final
    python eval_sft.py --eval data/sft_eval_hard.jsonl --model_path tinker://f5a2363d-b90b-594d-b99e-f133aacac172:train:0/sampler_weights/final

The `tinker` CLI doesn't read `.env`. Export the key first: `set -a; source .env; set +a`.

`data/decisions*.jsonl` and `data/sft_*.jsonl` aren't committed. Run `gen_streams.py` and
`build_sft.py` (below) to rebuild them. Both runs take seconds; `build_sft.py` downloads no_robots from Hugging Face.

## Pipeline (about 2k decision points, 2.5k SFT examples)
    # data/drafts/*.jsonl: 645 hand-written drafts with tagged triggers, labels and reply texts
    python gen_streams.py            # drafts -> typing streams + decision points -> data/decisions.jsonl (offline)
    # labels + integrate/respond texts are authored in the drafts (by Claude), so there is no teacher-labeling step
    python build_sft.py              # + general chat data at 2:1         -> data/sft_train.jsonl / sft_eval.jsonl
    python eval_sft.py --base        # baseline
    python train_sft.py              # LoRA SFT                            -> runs/sft/
    python eval_sft.py               # fine-tuned

## Hard eval set (eval only, never trained on)
    python fetch_style_refs.py       # real WildChat messages + MS MARCO queries -> data/style_refs/ (style reference)
    # data/drafts_eval/*.jsonl: 149 drafts written in that style (lookups use real queries)
    python gen_streams.py --drafts data/drafts_eval --hard --eval_frac 1 --id_prefix hard_ --out data/decisions_hard.jsonl
    python build_sft.py --inp data/decisions_hard.jsonl --train_out /dev/null --eval_out data/sft_eval_hard.jsonl
    python eval_sft.py --eval data/sft_eval_hard.jsonl [--base]

## Files
- schema.py: event serialization, action schema, system prompt, action parser
- data/drafts/: source text + labels per scenario (lookup, mark, quoted, respond, plain)
- data/drafts_eval/, data/style_refs/: hard eval drafts and the real-text style references behind them
- gen_streams.py: chunking, timing, typos, pauses, tool events, decision points
- tinker_utils.py: renderer + batched greedy sampling
- build_sft.py / train_sft.py / eval_sft.py: data mixing, training, evaluation
- fetch_style_refs.py: one-off download of the style references
- results/: SFT run logs, metrics and eval predictions

## Scaling up later
Add more drafts (about 600-700 gets you roughly 2k decision points, the post's size). `--repeats` reuses drafts
with new chunking, but repeating the same text pushes the model to memorize it, so prefer new drafts.
