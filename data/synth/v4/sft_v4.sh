#!/usr/bin/env bash
# v4 SFT on Tinker (PAID; presft_v4.sh prints the exact cost): teaches backchannel reactions on top of sft_v3b.
# Continues from the sft_v3b training state (same LoRA rank 32), with the sft_v3b rows replayed under the v4 prompt.
# Run only after presft_v4.sh passes:
#   bash ~/Downloads/interaction-model-playground/data/synth/v4/sft_v4.sh
# Resumable: if it stops, run it again; it continues from the last checkpoint in runs/sft_v4.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_v4_train.jsonl --eval ../data/synth/sft_v4_eval.jsonl \
  --log_path ../data/synth/runs/sft_v4 \
  --init_from 'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final' \
  --epochs 2 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --save_every 40 --approved
