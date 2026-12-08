#!/usr/bin/env bash
# DPO round, step 3: roll out sft_v41 on the DPO sessions (PAID: Tinker sampling, roughly $30-60; no training).
# The model acts at every decision point of 626 simulated typing sessions, 96 predictions at a time.
#   bash ~/Downloads/interaction-model-playground/data/synth/dpo/rollout.sh
# Resumable: if it stops, run it again with RESUME=1 in front; it replays what is already done.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
uv run python -m app.synth.dpo.rollout \
  --scenarios ../data/synth/dpo/scenarios_dpo.jsonl --out ../data/synth/dpo/rollout \
  --sampler 'tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final' \
  --concurrency 96 ${RESUME:+--resume}
echo "== done: tell Claude, the rollout is in data/synth/dpo/rollout/"
