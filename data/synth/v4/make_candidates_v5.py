"""raw/ -> scenarios_v5.jsonl: the v4.1 gap batch (free).

- story: StoryCommonsense 5-line stories (payoffs mid-text, the user keeps typing; emotions shift line to line)
- journal: two EmpatheticDialogues accounts with different source emotions joined as one entry (a reaction while
  typing, then a second, different moment)
- surprise: more EmpatheticDialogues 'surprised' accounts (non-scary twists)
- sensitive: EmpatheticDialogues devastated/sad and ISEAR sadness (gentle reactions at pauses)
Never reuses a text from earlier batches; the harm filter from batch 4 applies. Selection only; Claude labels.

  cd backend && uv run python ../data/synth/v4/make_candidates_v5.py
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import SourceText, _clean, is_conflicting, keyword_filter, load_texts, split, to_scenario  # noqa: E402

V4 = Path(__file__).resolve().parent
HARM = re.compile(r"\b(suicid\w*|kill (my|him|her)self|self.harm|overdos\w*|molest\w*|rap(e|ed|ist|ing)|sexual\w*|"
                  r"pedo\w*|incest|miscarri\w*|abort\w*|torture\w*|naked|nude|porn\w*)\b", re.I)
used = {json.loads(l)['id'] for f in ('scenarios.jsonl', 'scenarios_v2.jsonl', 'scenarios_v3.jsonl', 'scenarios_v4.jsonl')
        for l in (V4 / f).read_text().splitlines() if l.strip()}
used_text = {json.loads(l)['text'] for f in ('scenarios.jsonl', 'scenarios_v2.jsonl', 'scenarios_v3.jsonl', 'scenarios_v4.jsonl')
             for l in (V4 / f).read_text().splitlines() if l.strip()}
rng = random.Random(5)
ok = lambda t: t.id not in used and keyword_filter(t.text) and not is_conflicting(t.text) and not HARM.search(t.text)  # noqa: E731
pool = [t for t in load_texts(V4 / 'raw', ('empathetic', 'storycommonsense')) if ok(t)]
ed = [t for t in pool if t.source == 'empathetic' and 14 <= len(t.text.split()) <= 60]
story = [t for t in pool if t.source == 'storycommonsense']
rows = csv.reader(open(V4 / 'raw' / 'isear.csv', newline='', encoding='utf-8'))
next(rows)
isear = [SourceText(f'isear-{i}', 'isear', _clean(r[1]), {'emotion': r[0]}) for i, r in enumerate(rows)]
isear = [t for t in isear if r'sadness' == t.meta['emotion'] and len(t.text.split()) >= 12 and ok(t)]
for xs in (ed, story, isear):
    xs.sort(key=lambda t: t.id)
    rng.shuffle(xs)

picked = [SourceText(t.id, 'storycommonsense', t.text, {**t.meta, 'group': 'story'}) for t in story[:150]]
strong = [t for t in ed if t.meta['emotion'] in {'furious', 'angry', 'disgusted', 'terrified', 'surprised', 'excited',
                                                 'joyful', 'proud', 'devastated', 'sad', 'embarrassed', 'impressed'}]
taken = set()
pairs = 0
for a in strong:
    if pairs >= 120:
        break
    if a.id in taken:
        continue
    b = next((x for x in strong if x.id not in taken and x.id != a.id and x.meta['emotion'] != a.meta['emotion']), None)
    if b is None:
        break
    taken |= {a.id, b.id}
    picked.append(SourceText(f'edpair-{a.id}-{b.id}', 'empathetic', f'{a.text} {b.text}',
                             {'emotion': f"{a.meta['emotion']}+{b.meta['emotion']}", 'group': 'journal'}))
    pairs += 1
rest = [t for t in ed if t.id not in taken]
picked += [SourceText(t.id, 'empathetic', t.text, {**t.meta, 'group': 'surprise'})
           for t in [t for t in rest if t.meta['emotion'] == 'surprised'][:120]]
picked += [SourceText(t.id, 'empathetic', t.text, {**t.meta, 'group': 'sensitive'})
           for t in [t for t in rest if t.meta['emotion'] in ('devastated', 'sad')][:40]]
picked += [SourceText(t.id, 'isear', t.text, {**t.meta, 'group': 'sensitive'}) for t in isear[:20]]
picked = [t for t in picked if t.text not in used_text]
picked = split(picked, eval_fraction=0.15, seed=5)
out = [json.dumps({'id': s.id, 'category': s.category, 'text': s.text, 'instruction': None, 'instruction_position': 'none',
                   'tools': [], 'noise': {}, 'split': s.split, 'factors': {**s.factors, 'group': t.meta['group']}},
                  ensure_ascii=False) for t, s in ((t, to_scenario(t)) for t in picked)]
(V4 / 'scenarios_v5.jsonl').write_text('\n'.join(out) + '\n')
print('scenarios_v5:', dict(Counter(t.meta['group'] for t in picked)), '| eval:', sum(t.meta['split'] == 'eval' for t in picked))
