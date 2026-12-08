#!/usr/bin/env bash
# DPO v2: DPO + NLL anchor from sft_v41 on the combined round-1 + round-2 set (PAID; needs your go-ahead).
#   bash ~/Downloads/interaction-model-playground/data/synth/dpo/train_dpo2.sh
# Resumable: if it stops, run it again; it continues from the last checkpoint in runs/dpo_v2.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
uv run python -m app.synth.train.train_dpo \
  --train ../data/synth/dpo/dpo2_train.jsonl --eval ../data/synth/dpo/dpo2_eval.jsonl \
  --log_path ../data/synth/runs/dpo_v2 \
  --init_from 'tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/weights/final' \
  --ref_sampler 'tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final' \
  --beta 0.1 --alpha 0.2 --lr 1e-5 --epochs ${EPOCHS:-1} --batch_size 32 --approved
echo "== done: tell Claude, the run is in data/synth/runs/dpo_v2/"
