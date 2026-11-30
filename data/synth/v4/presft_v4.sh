#!/usr/bin/env bash
# Pre-SFT checks for v4 backchannel (free; no training). Run from anywhere:
#   bash ~/Downloads/interaction-model-playground/data/synth/v4/presft_v4.sh
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
echo "== 1/4 install dev tools (pytest)"; uv sync --group dev -q
echo "== 2/4 tests";                      uv run pytest -q | tail -2
echo "== 3/4 prompt lengths (real tokenizer)"; uv run python ../data/synth/v4/check_lengths_v4.py
echo "== 4/4 exact cost (estimate only, no Tinker call)"
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_v4_train.jsonl --eval ../data/synth/sft_v4_eval.jsonl \
  --log_path ../data/synth/runs/sft_v4 \
  --init_from 'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final' \
  --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --estimate-only
echo "== done: paste everything above to Claude"
