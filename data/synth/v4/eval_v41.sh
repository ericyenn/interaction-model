#!/usr/bin/env bash
# v4.1 evals on Tinker (paid, small). Run after sft_v41.sh finishes:
#   bash ~/Downloads/interaction-model-playground/data/synth/v4/eval_v41.sh
# Scores sft_v41 AND sft_v4 on the same relabeled v4.1 eval rows (emotion_acceptable uses each row's acceptable set),
# then sft_v41 on the held-out mark/idle set (finished steps are skipped: delete an output to redo it), then writes runs/sft_v41/report.md (free).
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
V41=$(python3 -c "import json;print([json.loads(l) for l in open('../data/synth/runs/sft_v41/checkpoints.jsonl') if '\"final\": true' in l][-1]['sampler_path'])")
V4='tinker://cc3c4eb5-3ec3-5755-b0de-0fdead9fb6a4:train:0/sampler_weights/final'
OUT=../data/synth/runs/sft_v41
echo "== 1/5 sft_v41 on v4.1 eval rows"
[ -f $OUT/eval_v41.json ] && echo "(done already, skipped)" || uv run python -m app.synth.run_eval --eval ../data/synth/sft_v41_eval_rows.jsonl --sampler "$V41" --prompt-version v4 --out $OUT/eval_v41.json --yes
echo "== 2/5 sft_v4 on v4.1 eval rows (same points, for comparison)"
[ -f $OUT/eval_v4_on_v41.json ] && echo "(done already, skipped)" || uv run python -m app.synth.run_eval --eval ../data/synth/sft_v41_eval_rows.jsonl --sampler "$V4" --prompt-version v4 --out $OUT/eval_v4_on_v41.json --yes
echo "== 3/5 sft_v41 on held-out mark/idle points"
[ -f $OUT/eval_mark_v41.json ] && echo "(done already, skipped)" || uv run python -m app.synth.run_eval --eval ../data/synth/v3/mark_eval_rows.jsonl --sampler "$V41" --prompt-version v4 --out $OUT/eval_mark_v41.json --yes
echo "== 4/5 (sft_v4 mark results reused from runs/sft_v4/eval_mark_v4.json)"
echo "== 5/5 report (free)"
uv run python ../data/synth/v4/report_v41.py
echo "== done: tell Claude, results are in data/synth/runs/sft_v41/"
