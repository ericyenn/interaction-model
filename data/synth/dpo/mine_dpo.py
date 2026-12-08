"""Rule-mined DPO candidates from a rollout (free, offline). Run from backend/.

  uv run python ../data/synth/dpo/mine_dpo.py [rollout_dir] [scenarios.jsonl]
      -> <rollout_dir>/mined.jsonl and a report: counts per rule and group, and, where a hand correction
         exists for the same point (review/corrections*.jsonl over review/items.json), how often the rule agrees.
Defaults: rollout/ and scenarios_dpo.jsonl (round 1).
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.dpo.mine import mine  # noqa: E402
from app.synth.dpo.rollout import stream_key  # noqa: E402

DPO = Path(__file__).resolve().parent


def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else DPO / 'rollout'
    scen_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DPO / 'scenarios_dpo.jsonl'
    scenarios = {r['id']: r for r in lines(scen_path)}
    sources = {r['id']: r for r in lines(ROOT / 'data' / 'synth' / 'v3' / 'scenarios.jsonl')}
    log = {x['key']: x for x in lines(run / 'rollout_log.jsonl')}
    flagged = set(json.loads((DPO / 'flagged.json').read_text())) if (DPO / 'flagged.json').exists() else set()
    if (run / 'redo_sessions.json').exists():  # sessions whose rollout broke here and were rolled out again elsewhere
        flagged |= set(json.loads((run / 'redo_sessions.json').read_text()))
    points = [p for p in lines(run / 'points.jsonl') if p['session_id'] not in flagged]
    out = mine(points, log, scenarios, sources, stream_key)
    (run / 'mined.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in out))
    print(f'{len(out)} mined from {len(points)} points')
    print('by rule:', dict(Counter(c['rule'] for c in out).most_common()))
    print('by rule/split:', dict(Counter(f"{c['rule']}/{c['split']}" for c in out).most_common()))
    print('by group:', dict(Counter(c['group'] for c in out).most_common()))

    items_path = DPO / 'review' / 'items.json'
    if not items_path.exists() or run != DPO / 'rollout':
        return 0
    items = json.loads(items_path.read_text())
    hand = {}
    for f in sorted((DPO / 'review').glob('corrections*.jsonl')):
        for c in lines(f):
            hand[items[c['n']]['key']] = c['action']
    reviewed = {it['key'] for it in items}
    agree, disagree, unreviewed_ok = Counter(), [], Counter()
    for c in out:
        if c['key'] in hand:
            h = hand[c['key']]
            same = h['action'] == c['chosen']['action'] and h.get('source') == c['chosen'].get('source')
            (agree.__setitem__(c['rule'], agree[c['rule']] + 1) if same else disagree.append((c['key'], c['rule'], h)))
        elif c['key'] in reviewed:
            unreviewed_ok[c['rule']] += 1   # I saw this point and left the model's action as right
    print('agrees with a hand correction:', dict(agree))
    print('disagrees with a hand correction:', len(disagree), Counter(r for _, r, _ in disagree))
    for k, r, h in disagree[:25]:
        print('  ', k, r, '-> hand:', json.dumps(h)[:110])
    print('mined where the hand review left the model alone:', dict(unreviewed_ok))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
