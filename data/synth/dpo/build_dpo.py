"""DPO round data (free, offline). Run from backend/.

  uv run python ../data/synth/dpo/build_dpo.py items   # rollout -> review/items.json (+ review/chunk_NN.txt to read)
  uv run python ../data/synth/dpo/build_dpo.py pairs   # items + review/corrections.jsonl -> dpo_{train,eval}.jsonl,
                                                       #   dpo_eval_rows.jsonl (run_eval gold) and build_report.json
Corrections: one JSON line per wrong item, {"n": <item index>, "action": {...}} (the right action); every item not
listed counts as right. A correction is checked against the DPO rules before it is used.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.checks import check_point, current_text_of  # noqa: E402
from app.synth.dpo.review import build_pairs, eval_rows, review_items  # noqa: E402

DPO = Path(__file__).resolve().parent
RUN, REVIEW = DPO / 'rollout', DPO / 'review'


def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def items_cmd():
    splits = {r['id']: r['split'] for r in lines(DPO / 'scenarios_dpo.jsonl')}
    flagged = set(json.loads((DPO / 'flagged.json').read_text())) if (DPO / 'flagged.json').exists() else set()
    points = [p for p in lines(RUN / 'points.jsonl') if p['session_id'] not in flagged]
    items = review_items(points, lines(RUN / 'rollout_log.jsonl'), splits)
    REVIEW.mkdir(exist_ok=True)
    (REVIEW / 'items.json').write_text(json.dumps(items, ensure_ascii=False))
    print(f'{len(items)} items from {len(points)} points;', dict(Counter(
        'idle' if (i['model'] or {}).get('action') == 'idle' else (i['model'] or {}).get('action', 'unparseable') for i in items)))


def pairs_cmd():
    items = json.loads((REVIEW / 'items.json').read_text())
    corr, bad = {}, []
    for f in sorted(REVIEW.glob('corrections*.jsonl')):
        for c in lines(f):
            problems = check_point(items[c['n']]['stream_text'], c['action'], 'v4', rules='dpo')
            (bad.append((c['n'], problems)) if problems else corr.__setitem__(c['n'], c['action']))
    if bad:
        print('corrections failing the checks (fix them first):', bad[:10])
        return 1
    rows = build_pairs(items, corr, anchor_share=1 / 3, seed=0)
    for split in ('train', 'eval'):
        (DPO / f'dpo_{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n'
                                                       for r in rows if r['split'] == split))
    ev = eval_rows(items, corr)
    (DPO / 'dpo_eval_rows.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in ev))
    kinds = Counter((r['split'], r['kind']) for r in rows)
    mistakes = Counter(f"{json.loads(r['rejected'])['action']}->{json.loads(r['chosen'])['action']}" for r in rows if r['rejected'])
    report = {'items': len(items), 'corrections': len(corr), 'rows': {f'{a}/{b}': n for (a, b), n in kinds.items()},
              'mistakes': dict(mistakes.most_common()), 'eval_rows': len(ev)}
    (DPO / 'build_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    raise SystemExit(items_cmd() if cmd == 'items' else pairs_cmd() if cmd == 'pairs' else print(__doc__))
