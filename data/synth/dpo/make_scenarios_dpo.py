"""raw/ + earlier scenario files -> data/synth/dpo/scenarios_dpo.jsonl: the DPO round's sessions (free).

Aimed at what sft_v41 gets wrong (plan 2026-12-02):
- react: strong EmpatheticDialogues accounts and StoryCommonsense stories (level-2 moments, mid-sentence reactions)
- horror: two-sentence horror (a reveal that should get a reaction the moment it lands)
- joke: reddit jokes (react at the punchline, not the setup)
- lookup: v3 grid sessions (speak while still on topic, skip once moved on, hold mid-clause, contradictions)
- long: 3-4 v3 sessions joined (many lookups, several answers waiting at once)
- mixed: a lookup session and a reaction text joined (both behaviors in one stream)
Reaction texts never reuse a text from earlier batches; lookup sessions reuse v3 train sessions under a new
simulation seed (the eval split stays eval). 15% of sessions are held out for the DPO eval.

  cd backend && uv run python ../data/synth/dpo/make_scenarios_dpo.py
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

D, V4, V3 = ROOT / 'data' / 'synth', ROOT / 'data' / 'synth' / 'v4', ROOT / 'data' / 'synth' / 'v3'
OUT = Path(__file__).resolve().parent / 'scenarios_dpo.jsonl'
HARM = re.compile(r"\b(suicid\w*|kill (my|him|her)self|self.harm|overdos\w*|molest\w*|rap(e|ed|ist|ing)|sexual\w*|"
                  r"pedo\w*|incest|miscarri\w*|abort\w*|torture\w*|naked|nude|porn\w*|nigg\w*|fag\w*|retard\w*|"
                  r"jew\w*|muslim\w*|black (guy|man|woman|people)|mexican\w*|asian\w*|gay|lesbian\w*|trans\w*|"
                  r"dick|cock|pussy|tits?|boobs?|cum|penis|vagina|sex|hitler|holocaust|nazi\w*|slave\w*)\b", re.I)
EVAL_FRACTION = 0.15
rng = random.Random(1202)


def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


used = set()
for f in sorted(V4.glob('scenarios*.jsonl')):
    for r in lines(f):
        used |= {r['id'], r['text']}
EXCLUDE = set(json.loads((Path(__file__).resolve().parent / 'exclude.json').read_text()))  # reviewed: offensive or harmful
ok = lambda t: (t.id not in EXCLUDE and t.id not in used and t.text not in used and keyword_filter(t.text) and not is_conflicting(t.text)  # noqa: E731
                and not HARM.search(t.text))


def split_of(sid):
    return 'eval' if int(hashlib.sha256(f'dpo:{sid}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < EVAL_FRACTION else 'train'


def reaction(t, group):
    return {'id': f'dpo-{t.id}', 'category': 'dpo', 'text': t.text, 'instruction': None, 'instruction_position': 'none',
            'tools': [], 'noise': {}, 'split': split_of(t.id), 'factors': {'group': group, 'source': t.source}}


def pick(texts, n, cond=lambda t: True):
    pool = sorted((t for t in texts if ok(t) and cond(t)), key=lambda t: t.id)
    rng.shuffle(pool)
    return pool[:n]


raw = V4 / 'raw'
ed = load_texts(raw, ('empathetic',))
story = load_texts(raw, ('storycommonsense',))
horror = load_texts(raw, ('horror',))
jokes = load_texts(raw, ('jokes',))
out = []
out += [reaction(t, 'react') for t in pick(ed, 150, lambda t: is_strong(t) and 12 <= len(t.text.split()) <= 70)]
out += [reaction(t, 'react') for t in pick(story, 40)]
APPROVED = set(json.loads((Path(__file__).resolve().parent / 'approved_jokes_horror.json').read_text()))  # read one by one
out += [reaction(t, 'horror') for t in sorted(horror, key=lambda t: t.id) if t.id in APPROVED and ok(t)]
out += [reaction(t, 'joke') for t in sorted(jokes, key=lambda t: t.id) if t.id in APPROVED and ok(t)]

v3 = [r for r in lines(V3 / 'scenarios.jsonl')]
by_group = {}
for r in v3:
    by_group.setdefault(r['factors']['group'], []).append(r)
for g in by_group.values():
    rng.shuffle(g)


def as_dpo(r, group, sid=None):
    sid = sid or f'dpo-{r["id"]}'
    return {**r, 'id': sid, 'category': 'dpo', 'split': 'eval' if r['split'] == 'eval' else split_of(sid),
            'factors': {**r.get('factors', {}), 'group': group, 'from': r['id']}}


for g, n in (('hold_respond', 60), ('respond_paused', 30), ('skip_moved', 40), ('two_in_flight', 30), ('interrupt', 20)):
    out += [as_dpo(r, 'lookup') for r in by_group[g][:n]]

train_v3 = [r for r in v3 if r['split'] == 'train' and r['factors']['group'] in
            ('hold_respond', 'respond_paused', 'two_in_flight', 'skip_moved', 'self_factual')]
rng.shuffle(train_v3)


def join(parts, sid, group):
    text = ' '.join(p['text'].strip() for p in parts)
    tools = [t for p in parts for t in p.get('tools', [])]
    first = next((p for p in parts if p.get('instruction')), None)
    return {'id': sid, 'category': 'dpo', 'text': text,
            'instruction': first['instruction'] if first else None,
            'instruction_position': 'middle' if first else 'none', 'tools': tools, 'noise': {},
            'split': split_of(sid), 'factors': {'group': group, 'from': [p['id'] for p in parts]}}


i = 0
for k in range(70):  # long: 3-4 lookup sessions in one stream
    n = 3 + k % 2
    parts = [train_v3[(i + j) % len(train_v3)] for j in range(n)]
    i += n
    if len(parts) == n:
        out.append(join(parts, f'dpo-long-{k}', 'long'))
mix_texts = pick(ed, 60, lambda t: is_strong(t) and 12 <= len(t.text.split()) <= 50)
for k, t in enumerate(mix_texts):  # mixed: a lookup session and a reaction text, either order
    lk = train_v3[i % len(train_v3)]
    i += 1
    rt = {'id': t.id, 'text': t.text, 'tools': [], 'instruction': None}
    out.append(join([lk, rt] if k % 2 else [rt, lk], f'dpo-mix-{k}', 'mixed'))

ids = [r['id'] for r in out]
assert len(ids) == len(set(ids)), 'duplicate ids'
OUT.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out))
print(f'{OUT.name}: {len(out)} sessions', dict(Counter(r['factors']['group'] for r in out)),
      '| eval:', sum(r['split'] == 'eval' for r in out))
