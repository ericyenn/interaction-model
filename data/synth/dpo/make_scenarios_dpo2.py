"""raw/ + earlier scenario files -> data/synth/dpo/scenarios_dpo2.jsonl: the second, larger DPO rollout (free).

Round 2 is mined by rules (mine_dpo.py) for timing, and hand-reviewed only for reactions, so it can be about twice
the size of round 1:
- lookup: every v3 session (all groups, 465), under a new simulation seed; v3 eval sessions stay eval
- long: 250 streams of 3-4 joined v3 train sessions (many lookups, topic changes, several answers waiting)
- mixed: 200 streams of a v3 train session and a fresh EmpatheticDialogues text, either order
- react: 200 fresh EmpatheticDialogues texts and 60 StoryCommonsense stories (none used in earlier batches or round 1)
- joke, horror: the hand-approved round-1 texts again, under the new seed (same split as in round 1)
Ids start with dpo2- so round-1 and round-2 points never collide.

  cd backend && uv run python ../data/synth/dpo/make_scenarios_dpo2.py
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import is_conflicting, is_strong, keyword_filter, load_texts  # noqa: E402

HERE = Path(__file__).resolve().parent
V4, V3 = ROOT / 'data' / 'synth' / 'v4', ROOT / 'data' / 'synth' / 'v3'
OUT = HERE / 'scenarios_dpo2.jsonl'
rng = random.Random(1203)
HARM = re.compile(r"\b(suicid\w*|kill (my|him|her)self|self.harm|overdos\w*|molest\w*|rap(e|ed|ist|ing)|sexual\w*|"
                  r"pedo\w*|incest|miscarri\w*|abort\w*|torture\w*|naked|nude|porn\w*|nigg\w*|fag\w*|retard\w*|"
                  r"jew\w*|muslim\w*|black (guy|man|woman|people)|mexican\w*|asian\w*|gay|lesbian\w*|trans\w*|"
                  r"dick|cock|pussy|tits?|boobs?|cum|penis|vagina|sex|hitler|holocaust|nazi\w*|slave\w*)\b", re.I)  # as round 1


def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def split_of(sid):  # the round-1 rule, so a reused text keeps its split
    return 'eval' if int(hashlib.sha256(f'dpo:{sid}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.15 else 'train'


used = set()
for f in [*sorted(V4.glob('scenarios*.jsonl')), HERE / 'scenarios_dpo.jsonl']:
    for r in lines(f):
        used |= {r['id'], r['text'], r['id'].removeprefix('dpo-')}
        for part in (r.get('factors') or {}).get('from', []) if isinstance((r.get('factors') or {}).get('from'), list) else []:
            used.add(part)
EXCLUDE = set(json.loads((HERE / 'exclude.json').read_text()))
APPROVED = set(json.loads((HERE / 'approved_jokes_horror.json').read_text()))


def ok(t):
    return (t.id not in EXCLUDE and t.id not in used and t.text not in used and keyword_filter(t.text)
            and not is_conflicting(t.text) and not HARM.search(t.text))


def reaction(t, group, prefix='dpo2'):
    return {'id': f'{prefix}-{t.id}', 'category': 'dpo', 'text': t.text, 'instruction': None,
            'instruction_position': 'none', 'tools': [], 'noise': {}, 'split': split_of(t.id),
            'factors': {'group': group, 'source': t.source}}


def pick(texts, n, cond=lambda t: True):
    pool = sorted((t for t in texts if ok(t) and cond(t)), key=lambda t: t.id)
    rng.shuffle(pool)
    return pool[:n]


raw = V4 / 'raw'
ed = load_texts(raw, ('empathetic',))
story = load_texts(raw, ('storycommonsense',))
out = []
react_ed = pick(ed, 200, lambda t: is_strong(t) and 12 <= len(t.text.split()) <= 70)
used |= {t.id for t in react_ed}
out += [reaction(t, 'react') for t in react_ed]
out += [reaction(t, 'react') for t in pick(story, 60)]
for src, group in (('horror', 'horror'), ('jokes', 'joke')):
    out += [reaction(t, group) for t in sorted(load_texts(raw, (src,)), key=lambda t: t.id)
            if t.id in APPROVED and t.id not in EXCLUDE]

v3 = lines(V3 / 'scenarios.jsonl')
for r in v3:
    sid = f'dpo2-{r["id"]}'
    out.append({**r, 'id': sid, 'category': 'dpo', 'split': 'eval' if r['split'] == 'eval' else split_of(sid),
                'factors': {**r.get('factors', {}), 'group': 'lookup', 'from': r['id']}})

train_v3 = [r for r in v3 if r['split'] == 'train' and r['factors']['group'] in
            ('hold_respond', 'respond_paused', 'two_in_flight', 'skip_moved', 'self_factual', 'skip_answered')]


def join(parts, sid, group):
    first = next((p for p in parts if p.get('instruction')), None)
    return {'id': sid, 'category': 'dpo', 'text': ' '.join(p['text'].strip() for p in parts),
            'instruction': first['instruction'] if first else None,
            'instruction_position': 'middle' if first else 'none',
            'tools': [t for p in parts for t in p.get('tools', [])], 'noise': {},
            'split': split_of(sid), 'factors': {'group': group, 'from': [p['id'] for p in parts]}}


for k in range(250):
    parts = rng.sample(train_v3, 3 + k % 2)
    out.append(join(parts, f'dpo2-long-{k}', 'long'))
mix = pick(ed, 200, lambda t: is_strong(t) and 12 <= len(t.text.split()) <= 50)
for k, t in enumerate(mix):
    lk = rng.choice(train_v3)
    rt = {'id': t.id, 'text': t.text, 'tools': [], 'instruction': None}
    out.append(join([lk, rt] if k % 2 else [rt, lk], f'dpo2-mix-{k}', 'mixed'))

ids = [r['id'] for r in out]
assert len(ids) == len(set(ids)), 'duplicate ids'
OUT.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out))
print(f'{OUT.name}: {len(out)} sessions', dict(Counter(r['factors']['group'] for r in out)),
      dict(Counter(r['split'] for r in out)))
