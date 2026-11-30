#!/usr/bin/env bash
# v4 evals on Tinker (paid, small). Run:  bash ~/Downloads/interaction-model-playground/data/synth/v4/eval_v4.sh
# 1) the v4 eval rows: backchannel/idle points from the v4 runs + the sft_v3b held-out set (old actions), v4 prompt;
# 2) the sft_v3b held-out mark/idle set under the v4 prompt; 3) a free report comparing with sft_v3b.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
V4='tinker://cc3c4eb5-3ec3-5755-b0de-0fdead9fb6a4:train:0/sampler_weights/final'
OUT=../data/synth/runs/sft_v4
echo "== 1/3 sft_v4 on the v4 eval rows (reactions + delegate/skip/respond/hold)"
uv run python -m app.synth.run_eval --eval ../data/synth/sft_v4_eval_rows.jsonl --sampler "$V4" \
  --prompt-version v4 --out $OUT/eval_v4.json --yes
echo "== 2/3 sft_v4 on held-out mark/idle points"
uv run python -m app.synth.run_eval --eval ../data/synth/v3/mark_eval_rows.jsonl --sampler "$V4" \
  --prompt-version v4 --out $OUT/eval_mark_v4.json --yes
echo "== 3/3 report (free): v3b vs v4, plus sample reactions"
uv run python ../data/synth/v4/report_v4.py
echo "== done: tell Claude, results are in data/synth/runs/sft_v4/"
