"""raw/ -> scenarios_v4.jsonl: fourth batch, balancing the thin emotions (anger, disgust, surprise, sadness) with
first-person EmpatheticDialogues and ISEAR reports chosen by their source emotion label (selection only; Claude
labels every point as a reader). Never reuses a text from earlier batches (free).

  cd backend && uv run python ../data/synth/v4/make_candidates_v4.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import (SourceText, _clean, is_conflicting, keyword_filter, load_texts, select,  # noqa: E402
                               split, to_scenario)

GROUPS = {  # pick key -> (source, labels, quota)
    'ed_anger': ('empathetic', {'furious', 'angry'}, 200),
    'ed_disgust': ('empathetic', {'disgusted'}, 150),
    'ed_surprise': ('empathetic', {'surprised'}, 150),
    'ed_sadness': ('empathetic', {'sad', 'devastated'}, 60),
    'isear_anger': ('isear', {'anger'}, 120),
    'isear_disgust': ('isear', {'disgust'}, 120),
}
HARM = re.compile(r"\b(suicid\w*|kill (my|him|her)self|self.harm|overdos\w*|molest\w*|rap(e|ed|ist|ing)|sexual\w*|"
                  r"abus\w*|pedo\w*|incest|miscarri\w*|abort\w*|torture\w*|naked|nude|porn\w*)\b", re.I)

V4 = Path(__file__).resolve().parent
used = {json.loads(l)['id'] for f in ('scenarios.jsonl', 'scenarios_v2.jsonl', 'scenarios_v3.jsonl')
        for l in (V4 / f).read_text().splitlines() if l.strip()}


def isear_all(raw: Path):
    rows = csv.reader(open(raw / 'isear.csv', newline='', encoding='utf-8'))
    next(rows)
    for i, r in enumerate(rows):
        text = _clean(r[1])
        if len(text.split()) >= 12:
            yield SourceText(f'isear-{i}', 'isear', text, {'emotion': r[0]})


pool = [t for t in load_texts(V4 / 'raw', ('empathetic',))] + \
       [t for t in isear_all(V4 / 'raw') if keyword_filter(t.text) and not is_conflicting(t.text)]
pool = [t for t in pool if t.id not in used and not HARM.search(t.text)]
picked = []
for key, (src, labels, n) in GROUPS.items():
    group = [SourceText(t.id, key, t.text, t.meta) for t in pool if t.source == src and t.meta.get('emotion') in labels]
    for t in select(group, {key: n}, seed=4):
        picked.append(SourceText(t.id, src, t.text, {**t.meta, 'group': key}))
picked = split(picked, eval_fraction=0.15, seed=4)
rows = [json.dumps({'id': s.id, 'category': s.category, 'text': s.text, 'instruction': None,
                    'instruction_position': 'none', 'tools': [], 'noise': {}, 'split': s.split, 'factors': s.factors},
                   ensure_ascii=False) for s in map(to_scenario, picked)]
(V4 / 'scenarios_v4.jsonl').write_text('\n'.join(rows) + '\n')
print('scenarios_v4:', dict(Counter(t.meta['group'] for t in picked)), '| eval:', sum(t.meta['split'] == 'eval' for t in picked))
