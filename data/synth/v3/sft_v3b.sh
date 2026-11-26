#!/usr/bin/env bash
# v3b SFT on Tinker (PAID, about $5): same settings as the sft_v3 run, but the respond targets carry reply text.
# Starts fresh from sft_2000 (not from sft_v3). Run only after check_lengths_v3b.py passes:
#   bash ~/Downloads/interaction-model-playground/data/synth/v3/sft_v3b.sh
# Resumable: if it stops, run it again; it continues from the last checkpoint in runs/sft_v3b.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_v3b_train.jsonl --eval ../data/synth/sft_v3b_eval.jsonl \
  --log_path ../data/synth/runs/sft_v3b \
  --init_from 'tinker://5a8deabf-6458-5d85-b5c3-0845f73ae9b6:train:0/weights/final' \
  --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --save_every 20
