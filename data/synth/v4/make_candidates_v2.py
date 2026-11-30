"""raw/ -> scenarios_v2.jsonl: the second, reaction-dense batch (sources.QUOTAS_V2, `is_strong` texts only),
never reusing a text from scenarios.jsonl; train/eval split by text id (free).

  cd backend && uv run python ../data/synth/v4/make_candidates_v2.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import QUOTAS_V2, V2_SOURCES, is_strong, load_texts, select, split, to_scenario  # noqa: E402

V4 = Path(__file__).resolve().parent
used = {json.loads(l)['id'] for l in (V4 / 'scenarios.jsonl').read_text().splitlines() if l.strip()}
texts = [t for t in load_texts(V4 / 'raw', V2_SOURCES) if is_strong(t) and t.id not in used]
print('strong, unused:', dict(Counter(t.source for t in texts)))
picked = split(select(texts, QUOTAS_V2, seed=2), eval_fraction=0.15, seed=2)
rows = []
for t in picked:
    s = to_scenario(t)
    rows.append(json.dumps({'id': s.id, 'category': s.category, 'text': s.text, 'instruction': None,
                            'instruction_position': 'none', 'tools': [], 'noise': {}, 'split': s.split,
                            'factors': s.factors}, ensure_ascii=False))
(V4 / 'scenarios_v2.jsonl').write_text('\n'.join(rows) + '\n')
print('scenarios_v2:', dict(Counter(t.source for t in picked)), '| eval:', sum(t.meta['split'] == 'eval' for t in picked))
