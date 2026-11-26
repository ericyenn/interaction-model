#!/usr/bin/env bash
# Pre-SFT checks for v3b (free; no training). Run from anywhere:
#   bash ~/Downloads/interaction-model-playground/data/synth/v3/presft_v3b.sh
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
echo "== 1/4 install dev tools (pytest)"; uv sync --group dev -q
echo "== 2/4 tests";                      uv run pytest -q | tail -2
echo "== 3/4 prompt lengths (real tokenizer)"; uv run python ../data/synth/v3/check_lengths_v3b.py
echo "== 4/4 exact cost (estimate only, no Tinker call)"
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_v3b_train.jsonl --eval ../data/synth/sft_v3b_eval.jsonl \
  --log_path ../data/synth/runs/sft_v3b \
  --init_from 'tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/weights/final' \
  --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --estimate-only
echo "== done: paste everything above to Claude"
