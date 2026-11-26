#!/usr/bin/env bash
# Parity check: sft_v3b served on Modal vs the same model on Tinker. Costs Modal GPU time only (a few minutes).
# Needs serving/README.md steps 1-5 done (MODAL_URL / MODAL_KEY / MODAL_SECRET in .env).
#   bash ~/Downloads/interaction-model-playground/data/synth/v3/eval_v3b_modal.sh
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
OUT=../data/synth/runs/sft_v3b
echo "== 1/3 Modal on the held-out v3 set"
uv run python -m app.synth.run_eval --eval ../data/synth/sft_v3b_eval_rows.jsonl --backend modal \
  --prompt-version v3 --out $OUT/eval_v3b_modal.json --yes
echo "== 2/3 Modal on the held-out mark/idle set"
uv run python -m app.synth.run_eval --eval ../data/synth/v3/mark_eval_rows.jsonl --backend modal \
  --prompt-version v3 --out $OUT/eval_mark_v3b_modal.json --yes
echo "== 3/3 report (adds a modal column)"
uv run python ../data/synth/v3/report_v3b.py
echo "== done: the modal column should match sft_v3b within a point or two"
