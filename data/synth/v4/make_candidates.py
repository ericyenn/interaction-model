"""raw/ -> candidates.jsonl: filtered texts, about 3x each source quota, train/eval split by text id (free).

  cd backend && uv run python ../data/synth/v4/make_candidates.py
"""
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import QUOTAS, load_texts, select, split  # noqa: E402

V4 = Path(__file__).resolve().parent
texts = load_texts(V4 / 'raw')
print('usable after filters:', dict(Counter(t.source for t in texts)))
cands = split(select(texts, {k: 3 * v for k, v in QUOTAS.items()}, seed=0), eval_fraction=0.15, seed=0)
(V4 / 'candidates.jsonl').write_text(''.join(json.dumps(asdict(t)) + '\n' for t in cands))
print('candidates:', dict(Counter(t.source for t in cands)), '| eval:', sum(t.meta['split'] == 'eval' for t in cands))
