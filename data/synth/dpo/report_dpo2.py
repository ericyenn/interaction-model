"""sft_v41 vs dpo_v2 (free, offline): writes runs/dpo_v2/report.md. Run from backend/ after eval_dpo.sh."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.score import score  # noqa: E402

R, D = ROOT / 'data/synth/runs', ROOT / 'data/synth'
KEYS = ('reaction_recall', 'false_reaction_rate', 'premature_reaction', 'emotion_agreement', 'emotion_acceptable',
        'level_agreement', 'idle_correctness', 'hold_correctness', 'reply_grounded', 'source_accuracy')
MARK = ('mark_recall', 'mark_precision', 'false_mark_rate', 'span_recall', 'idle_correctness')


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def rows_of(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def fmt(r):
    return '-' if not r or r.get('value') is None else f"{r['value']:.3f} (n={r['n']})"


def scored(rows, res):
    return score(rows, res['predictions'])['overall'] if res else {}


out = ['# dpo_v2 vs sft_v41', '']
rows = rows_of(D / 'dpo/dpo2_eval_rows.jsonl')
a, b = scored(rows, load(R / 'dpo_v2/eval_v41_dpo_rows.json')), scored(rows, load(R / 'dpo_v2/eval_dpo_rows.json'))
out += ['## Held-out DPO sessions (gold = reviewed labels under the new timing rules)', '',
        '| metric | sft_v41 | dpo_v2 |', '|---|---|---|']
out += [f'| {k} | {fmt(a.get(k))} | {fmt(b.get(k))} |' for k in KEYS]
for name in ('idle', 'backchannel', 'respond', 'skip', 'delegate', 'mark'):
    out += [f"| accuracy[{name}] | {fmt((a.get('accuracy') or {}).get(name))} | {fmt((b.get('accuracy') or {}).get(name))} |"]
rows41 = rows_of(D / 'sft_v41_eval_rows.jsonl')
a, b = scored(rows41, load(R / 'sft_v41/eval_v41.json')), scored(rows41, load(R / 'dpo_v2/eval_v41rows.json'))
out += ['', '## v4.1 eval rows (old timing rules: regression check)', '', '| metric | sft_v41 | dpo_v2 |', '|---|---|---|']
out += [f'| {k} | {fmt(a.get(k))} | {fmt(b.get(k))} |' for k in KEYS]
ma, mb = load(R / 'sft_v41/eval_mark_v41.json'), load(R / 'dpo_v2/eval_mark.json')
if mb:
    a, b = (ma or {}).get('scores', {}).get('overall', {}), mb['scores']['overall']
    out += ['', '## Held-out mark/idle', '', '| metric | sft_v41 | dpo_v2 |', '|---|---|---|']
    out += [f'| {k} | {fmt(a.get(k))} | {fmt(b.get(k))} |' for k in MARK]
m = [json.loads(l) for l in (R / 'dpo_v2/metrics.jsonl').read_text().splitlines()] if (R / 'dpo_v2/metrics.jsonl').exists() else []
ev = [x for x in m if 'eval_accuracy' in x]
if ev:
    out += ['', '## Held-out pairs during training', '', '| step | pref. accuracy | margin | chosen log-prob |', '|---|---|---|---|']
    out += [f"| {x['step']} | {x['eval_accuracy']:.3f} | {x['eval_margin']:.3f} | {x['eval_chosen_logprob']:.3f} |" for x in ev]
(R / 'dpo_v2/report.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
