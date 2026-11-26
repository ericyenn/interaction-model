#!/usr/bin/env bash
# v3b evals on Tinker (paid, small). Run:  bash ~/Downloads/interaction-model-playground/data/synth/v3/eval_v3b.sh
# Same points as the sft_v3 eval, so the numbers compare directly with runs/sft_v3/eval_*.json.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
V3B='tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/sampler_weights/final'
OUT=../data/synth/runs/sft_v3b
echo "== 1/3 sft_v3b on the held-out set (delegate / skip / respond / hold, with reply text)"
uv run python -m app.synth.run_eval --eval ../data/synth/sft_v3b_eval_rows.jsonl --sampler "$V3B" \
  --prompt-version v3 --out $OUT/eval_v3b.json --yes
echo "== 2/3 sft_v3b on held-out mark/idle points"
uv run python -m app.synth.run_eval --eval ../data/synth/v3/mark_eval_rows.jsonl --sampler "$V3B" \
  --prompt-version v3 --out $OUT/eval_mark_v3b.json --yes
echo "== 3/3 report (free): v3 vs v3b, plus sample replies"
uv run python ../data/synth/v3/report_v3b.py
echo "== done: tell Claude, results are in data/synth/runs/sft_v3b/"
