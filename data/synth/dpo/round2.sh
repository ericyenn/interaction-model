#!/usr/bin/env bash
# DPO round 2 data (PAID: Tinker sampling only, roughly $60-120; no training).
#   bash ~/Downloads/interaction-model-playground/data/synth/dpo/round2.sh
# 1. scenarios_dpo2.jsonl: ~1,370 sessions (free)
# 2. roll out sft_v41 on them into rollout2/ (paid; resumable: run again with RESUME=1 in front)
# 3. mine timing pairs from rollout/ and rollout2/ by rule (free)
# 4. write the mined speak replies with sft_v41 (paid, small)
# 5. list round 2's reaction moments for Claude's review (free)
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
D=../data/synth/dpo
V41='tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final'
[ -f $D/scenarios_dpo2.jsonl ] || uv run python $D/make_scenarios_dpo2.py
echo "== rollout (sft_v41 on round 2)"
uv run python -m app.synth.dpo.rollout --scenarios $D/scenarios_dpo2.jsonl --out $D/rollout2 \
  --sampler "$V41" --concurrency 128 --seed 22 --budget 800 ${RESUME:+--resume}
echo "== mine"
uv run python $D/mine_dpo.py $D/rollout $D/scenarios_dpo.jsonl
uv run python $D/mine_dpo.py $D/rollout2 $D/scenarios_dpo2.jsonl
echo "== fill speak replies"
uv run python $D/fill_dpo.py $D/rollout --concurrency 64
uv run python $D/fill_dpo.py $D/rollout2 --concurrency 64
uv run python $D/build_dpo2.py items2
echo "== done: tell Claude, round 2 is in data/synth/dpo/rollout2/ (reaction review next)"
