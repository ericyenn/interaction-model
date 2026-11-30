#!/usr/bin/env bash
# v4.1 SFT on Tinker (PAID; presft_v41.sh prints the exact cost). Redo of sft_v4 from sft_v3b with relabeled
# reactions, the run_v5 gap batch and 123 extra mark replay rows; 1 epoch (sft_v4's eval loss rose in epoch 2).
# If Tinker reports the checkpoint storage limit first: uv run python ../data/synth/clean_checkpoints.py --delete
#   bash ~/Downloads/interaction-model-playground/data/synth/v4/sft_v41.sh
# Resumable: if it stops, run it again; it continues from the last checkpoint in runs/sft_v41.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
uv run python -m app.synth.train.train_sft \
  --train ../data/synth/sft_v41_train.jsonl --eval ../data/synth/sft_v41_eval.jsonl \
  --log_path ../data/synth/runs/sft_v41 \
  --init_from 'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final' \
  --epochs 1 --rank 32 --lr 0.0001 --batch_size 32 --max_length 4096 --seed 0 --save_every 40 --approved
