"""v4.1: sft_v4 vs sft_v41 on the same relabeled v4.1 eval points (old actions also vs sft_v3b), plus v4 reaction metrics and sample reactions (free, offline).
Writes runs/sft_v41/report.md.

  cd backend && uv run python ../data/synth/v4/report_v41.py
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.checks import current_text_of  # noqa: E402
from app.synth.score import score  # noqa: E402

R, D = ROOT / 'data' / 'synth' / 'runs', ROOT / 'data' / 'synth'
OLD_KEYS = ('idle_correctness', 'hold_correctness', 'premature_respond', 'source_accuracy', 'reply_grounded',
            'mark_recall', 'mark_precision', 'false_mark_rate', 'span_recall', 'false_reaction_rate')
V4_KEYS = ('reaction_recall', 'false_reaction_rate', 'premature_reaction', 'emotion_agreement', 'emotion_acceptable',
           'level_agreement',
           'text_within_cap', 'idle_correctness')


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def rows_of(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def fmt(r):
    return '-' if r is None or r.get('value') is None else f"{r['value']:.3f} (n={r['n']})"


def sub(rows, preds, ids):
    rs = [r for r in rows if r['point_id'] in ids]
    return score(rs, [p for p in preds if p['point_id'] in ids])['overall']


out = ['# sft_v41 eval', '']
v41, v4 = load(R / 'sft_v41' / 'eval_v41.json'), load(R / 'sft_v41' / 'eval_v4_on_v41.json')
if not v41:
    sys.exit('no runs/sft_v41/eval_v41.json yet: run eval_v41.sh first')
rows = rows_of(D / 'sft_v41_eval_rows.jsonl')
preds = v41['predictions']
old_ids = {r['point_id'] for r in rows_of(D / 'sft_v3b_eval_rows.jsonl')}  # the old held-out set
new_ids = {r['point_id'] for r in rows} - old_ids
o, o4 = sub(rows, preds, new_ids), (sub(rows, v4['predictions'], new_ids) if v4 else {})
out += ['## Reactions (v4.1 eval points, relabeled gold)', '', '| metric | sft_v4 | sft_v41 |', '|---|---|---|']
out += [f'| {k} | {fmt(o4.get(k))} | {fmt(o.get(k))} |' for k in V4_KEYS] + ['']
by = {p['point_id']: p['action'] or {} for p in preds}
conf = Counter()
for r in rows:
    if r['point_id'] in new_ids and r['gold']['action'] == 'backchannel':
        conf[(r['gold']['emotion'], by.get(r['point_id'], {}).get('emotion') or by.get(r['point_id'], {}).get('action'))] += 1
emos = ('joy', 'fear', 'sadness', 'anger', 'disgust', 'surprise')
cols = emos + ('idle',)
out += ['### Gold emotion (rows) vs predicted (columns)', '', '| gold | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
out += [f'| {g} | ' + ' | '.join(str(conf[(g, c)]) for c in cols) + ' |' for g in emos] + ['']
old = load(R / 'sft_v3b' / 'eval_v3b.json')
out += ['## Old actions (sft_v3b held-out set, same points)', '', '| metric | sft_v3b (v3 prompt) | sft_v41 (v4 prompt) |', '|---|---|---|']
b = sub(rows, preds, old_ids)
a = old['scores']['overall'] if old else {}
out += [f'| {k} | {fmt(a.get(k))} | {fmt(b.get(k))} |' for k in OLD_KEYS]
for name in ('idle', 'delegate', 'respond', 'skip'):
    out += [f"| accuracy[{name}] | {fmt((a.get('accuracy') or {}).get(name))} | {fmt(b['accuracy'].get(name))} |"]
out += ['']
mk_old, mk_v4, mk_new = load(R / 'sft_v3b' / 'eval_mark_v3b.json'), load(R / 'sft_v4' / 'eval_mark_v4.json'), load(R / 'sft_v41' / 'eval_mark_v41.json')
if mk_new:
    a, c, b = ((mk_old or {}).get('scores', {}).get('overall', {}), (mk_v4 or {}).get('scores', {}).get('overall', {}),
               mk_new['scores']['overall'])
    out += ['## Mark/idle held-out set', '', '| metric | sft_v3b | sft_v4 | sft_v41 |', '|---|---|---|---|']
    out += [f'| {k} | {fmt(a.get(k))} | {fmt(c.get(k))} | {fmt(b.get(k))} |' for k in ('mark_recall', 'mark_precision', 'false_mark_rate',
                                                                     'span_recall', 'span_precision', 'idle_correctness',
                                                                     'false_reaction_rate')] + ['']
rng = random.Random(0)
samples = [r for r in rows if r['point_id'] in new_ids and (r['gold']['action'] == 'backchannel'
                                                              or by.get(r['point_id'], {}).get('action') == 'backchannel')]
rng.shuffle(samples)
out += ['## Sample reactions (gold vs predicted)', '']
for r in samples[:25]:
    t = current_text_of(r['stream_text'])[-160:].replace('\n', ' / ')
    g, p = r['gold'], by.get(r['point_id'], {})
    gs = f"{g['emotion']}{g['level']} \"{g['text']}\"" if g['action'] == 'backchannel' else 'idle'
    ps = f"{p.get('emotion')}{p.get('level')} \"{p.get('text')}\"" if p.get('action') == 'backchannel' else (p.get('action') or 'none')
    out += [f'- …{t}  \n  gold: {gs} · pred: {ps}']
(R / 'sft_v41' / 'report.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
