#!/usr/bin/env bash
# DPO round 2b (PAID: Tinker sampling, roughly half of round 2): roll out again the 704 round-2 sessions whose
# rollout broke when the transport locked after a timeout, then mine and fill them.
#   bash ~/Downloads/interaction-model-playground/data/synth/dpo/round2b.sh
# If a request fails now, the run stops instead of continuing; run it again with RESUME=1 in front.
set -euo pipefail
cd "$(dirname "$0")/../../../backend"
D=../data/synth/dpo
V41='tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final'
[ -f $D/scenarios_dpo2b.jsonl ] || uv run python $D/prepare_redo.py
echo "== rollout (sft_v41 on the broken sessions)"
uv run python -m app.synth.dpo.rollout --scenarios $D/scenarios_dpo2b.jsonl --out $D/rollout2b \
  --sampler "$V41" --concurrency 64 --seed 23 --budget 800 ${RESUME:+--resume}
echo "== mine + fill"
uv run python $D/mine_dpo.py $D/rollout2b $D/scenarios_dpo2b.jsonl
uv run python $D/fill_dpo.py $D/rollout2b --concurrency 32
uv run python $D/build_dpo2.py items2
echo "== done: tell Claude, round 2b is in data/synth/dpo/rollout2b/"
