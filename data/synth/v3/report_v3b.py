"""v3 vs v3b on the same eval points, plus sample replies (free, offline). Writes runs/sft_v3b/report.md.

  cd backend && uv run python ../data/synth/v3/report_v3b.py
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.checks import current_text_of, tool_results, ungrounded_terms  # noqa: E402

R = ROOT / 'data' / 'synth' / 'runs'
D = ROOT / 'data' / 'synth'
KEYS = ('idle_correctness', 'hold_correctness', 'premature_respond', 'source_accuracy', 'reply_grounded',
        'mark_recall', 'mark_precision', 'false_mark_rate', 'span_recall', 'span_precision')


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def per_action(rows, preds):
    by = {p['point_id']: (p['action'] or {}).get('action') for p in preds}
    tot, ok = Counter(), Counter()
    for r in rows:
        g = r['gold']['action']
        tot[g] += 1
        ok[g] += by.get(r['point_id']) == g
    return {a: (ok[a], tot[a]) for a in sorted(tot)}


def fmt(v):
    return '-' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)


out = ['# sft_v3 vs sft_v3b', '']
for label, a_path, b_path, rows_path in (
        ('held-out v3 set (delegate/skip/respond/hold)', R / 'sft_v3/eval_v3.json', R / 'sft_v3b/eval_v3b.json', D / 'sft_v3b_eval_rows.jsonl'),
        ('held-out mark/idle set', R / 'sft_v3/eval_mark_v3.json', R / 'sft_v3b/eval_mark_v3b.json', D / 'v3/mark_eval_rows.jsonl')):
    a, b = load(a_path), load(b_path)
    m = load(b_path.with_name(b_path.stem + '_modal.json'))
    if not b:
        out += [f'## {label}: no v3b results yet', '']
        continue
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    out += [f'## {label}', '', '| metric | sft_v3 | sft_v3b |' + (' modal |' if m else ''), '|---|---|---|' + ('---|' if m else '')]
    for k in KEYS:
        va = (a or {}).get('scores', {}).get('overall', {}).get(k, {}).get('value')
        vb = b['scores']['overall'].get(k, {}).get('value')
        vm = (m or {}).get('scores', {}).get('overall', {}).get(k, {}).get('value')
        if va is not None or vb is not None:
            out.append(f'| {k} | {fmt(va)} | {fmt(vb)} |' + (f' {fmt(vm)} |' if m else ''))
    pa = per_action(rows, a['predictions']) if a else {}
    pb = per_action(rows, b['predictions'])
    pm = per_action(rows, m['predictions']) if m else {}
    for act, (okb, n) in pb.items():
        oka = pa.get(act, ('-', n))[0]
        out.append(f'| {act} correct (n={n}) | {oka} | {okb} |' + (f' {pm.get(act, ("-", n))[0]} |' if m else ''))
    out.append(f'| failed / too long | {(a or {}).get("failed", {}).get("count", "-")} / {(a or {}).get("too_long", {}).get("count", "-")} '
               f'| {b["failed"]["count"]} / {b["too_long"]["count"]} |'
               + (f' {m["failed"]["count"]} / {m["too_long"]["count"]} |' if m else ''))
    out.append('')

b = load(R / 'sft_v3b/eval_v3b.json')
if b:
    rows = {r['point_id']: r for r in map(json.loads, (D / 'sft_v3b_eval_rows.jsonl').read_text().splitlines())}
    replies = [(rows[p['point_id']], p['action']) for p in b['predictions']
               if p['action'] and p['action'].get('action') == 'respond' and p['point_id'] in rows]
    lens = sorted(len(x.get('text', '')) for _, x in replies)
    out += ['## Replies', '', f'{len(replies)} predicted responds; reply length median {lens[len(lens) // 2] if lens else "-"}, '
            f'max {lens[-1] if lens else "-"} chars', '']
    random.Random(0).shuffle(replies)
    for r, p in replies[:20]:
        result = tool_results(r['stream_text']).get(p.get('source'), '')
        user = current_text_of(r['stream_text'])
        bad = ungrounded_terms(p.get('text', ''), result, user)
        gold = r['gold'].get('text', '(gold was ' + r['gold']['action'] + ')')
        out += [f'### {r["point_id"]}' + ('  — UNGROUNDED: ' + ', '.join(bad) if bad else ''),
                f'- user text (end): …{user[-200:]!r}', f'- result: {result[:240]!r}',
                f'- **model:** {p.get("text", "")}', f'- gold: {gold}', '']
(R / 'sft_v3b' / 'report.md').write_text('\n'.join(out))
print('\n'.join(out[:60]))
print(f'\nfull report: {R / "sft_v3b" / "report.md"}')
