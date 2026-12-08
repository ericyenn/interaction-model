#!/usr/bin/env bash
# DPO round, step 7: evals on Tinker (paid, small). sft_v41 and dpo_v1 on the same rows; finished steps are skipped.
#   bash ~/Downloads/interaction-model-playground/data/synth/dpo/eval_dpo.sh
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
DPO=$(python3 -c "import json;print([json.loads(l) for l in open('../data/synth/runs/dpo_v1/checkpoints.jsonl') if '\"final\": true' in l][-1]['sampler_path'])")
V41='tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final'
OUT=../data/synth/runs/dpo_v1
run() { [ -f "$4" ] && echo "(done already: $4)" || uv run python -m app.synth.run_eval --eval "$1" --sampler "$2" --prompt-version v4 --out "$4" --concurrency "$3" --yes; }
echo "== 1/5 dpo_v1 on held-out DPO sessions";   run ../data/synth/dpo/dpo_eval_rows.jsonl "$DPO" 32 $OUT/eval_dpo_rows.json
echo "== 2/5 sft_v41 on held-out DPO sessions";  run ../data/synth/dpo/dpo_eval_rows.jsonl "$V41" 32 $OUT/eval_v41_dpo_rows.json
echo "== 3/5 dpo_v1 on the v4.1 eval rows";      run ../data/synth/sft_v41_eval_rows.jsonl "$DPO" 32 $OUT/eval_v41rows.json
echo "== 4/5 dpo_v1 on held-out mark/idle";      run ../data/synth/v3/mark_eval_rows.jsonl "$DPO" 32 $OUT/eval_mark.json
echo "== 5/5 report (free)"; uv run python ../data/synth/dpo/report_dpo.py
echo "== done: tell Claude, results are in data/synth/runs/dpo_v1/"
