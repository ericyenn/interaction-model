"""The combined DPO set: round 1 (hand + mined) and round 2 (mined + hand-reviewed reactions). Free; run from backend/.

  uv run python ../data/synth/dpo/build_dpo2.py items2   # rollout2 -> review2/items.json: the reaction moments to
                                                         #   hand-review (sessions with a reaction text; every model
                                                         #   reaction, and idles at a clause end, comma or pause)
  uv run python ../data/synth/dpo/build_dpo2.py pairs    # -> dpo2_train.jsonl, dpo2_eval.jsonl, dpo2_eval_rows.jsonl,
                                                         #   build2_report.json
Sources, in priority order for a point (the first that labels it wins):
  hand corrections   review/corrections*.jsonl (round 1, over review/items.json) and review2/corrections*.jsonl
  mined              rollout/mined_filled.jsonl and rollout2/mined_filled.jsonl (fill_dpo.py output)
Anchors (the model's own action, NLL only) come from points a person or a rule looked at and found right: round-1
review items and round-2 reaction items left uncorrected, plus executed lookup actions (delegate, speak, skip) and
idles at a clause end, comma or pause that the rules did not flag. They make up a third of the rows, half of them
idles (so the push toward speaking and skipping does not turn into acting too often). No mined rule may supply more
than 40% of all pairs.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.schema import canonical_action  # noqa: E402
from app.synth.checks import check_point  # noqa: E402
from app.synth.dpo.review import _row, review_items, worth_review  # noqa: E402
from app.synth.dpo.rollout import stream_key  # noqa: E402

DPO = Path(__file__).resolve().parent
ANCHOR_SHARE = 1 / 3
IDLE_ANCHOR_SHARE = 0.5   # half the anchors are points where staying idle was right
RULE_CAP = 0.4            # no mined rule above this share of all pairs
REACTION_GROUPS = ('react', 'joke', 'horror', 'mixed')
RUNS = (('rollout', 'scenarios_dpo.jsonl'), ('rollout2', 'scenarios_dpo2.jsonl'), ('rollout2b', 'scenarios_dpo2b.jsonl'))


def redo(run: str) -> set[str]:
    """Sessions whose rollout in `run` broke and were rolled out again in a later run."""
    f = DPO / run / 'redo_sessions.json'
    return set(json.loads(f.read_text())) if f.exists() else set()


def lines(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def items2_cmd():
    scen = {r['id']: r for r in lines(DPO / 'scenarios_dpo2.jsonl')}
    items = []
    for run in ('rollout2', 'rollout2b'):
        skip = redo(run)
        points = [p for p in lines(DPO / run / 'points.jsonl') if p['session_id'] not in skip
                  and scen.get(p['session_id'], {}).get('factors', {}).get('group') in REACTION_GROUPS]
        items += review_items(points, lines(DPO / run / 'rollout_log.jsonl'), {k: v['split'] for k, v in scen.items()})
    items = [it for it in items if (it['model'] or {}).get('action') in ('idle', 'backchannel', None)]
    (DPO / 'review2').mkdir(exist_ok=True)
    (DPO / 'review2' / 'items.json').write_text(json.dumps(items, ensure_ascii=False))
    print(f'{len(items)} reaction items from {len(points)} points in reaction sessions;',
          dict(Counter((it['model'] or {}).get('action', 'unparseable') for it in items)))
    return 0


def hand(review_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    items = json.loads((review_dir / 'items.json').read_text()) if (review_dir / 'items.json').exists() else []
    corr, bad = {}, []
    for f in sorted(review_dir.glob('corrections*.jsonl')):
        for c in lines(f):
            it = items[c['n']]
            problems = check_point(it['stream_text'], c['action'], 'v4', rules='dpo')
            (bad.append((review_dir.name, c['n'], problems)) if problems else corr.__setitem__(it['key'], c['action']))
    if bad:
        raise SystemExit(f'hand corrections failing the checks: {bad[:10]}')
    return items, corr


def pairs_cmd():
    rows, used, why = [], set(), Counter()
    anchors, streams = [], {}

    def pair(item, chosen, rejected, source):
        if rejected is None or canonical_action(chosen, 'v4') == canonical_action(rejected, 'v4'):
            return
        rows.append({**_row(item, chosen, rejected, 'pair'), 'source': source})
        streams[item['key']] = item['stream_text']
        used.add(item['key'])
        why[(source, f"{rejected['action']}->{chosen['action']}")] += 1

    for rd in ('review', 'review2'):
        items, corr = hand(DPO / rd)
        for it in items:
            if it['key'] in corr:
                pair(it, corr[it['key']], it['model'], f'hand:{rd}')
        for it in items:
            if it['key'] not in corr and it['executed'] and it['model'] is not None:
                anchors.append(it)
    mined_rows = []
    for run, scen_file in RUNS:
        for c in lines(DPO / run / 'mined_filled.jsonl'):
            if c['session_id'] in redo(run) or c['key'] in used or (c['chosen'].get('action') == 'respond' and not c['chosen'].get('text')):
                continue
            if check_point(c['stream_text'], c['chosen'], 'v4', rules='dpo'):
                why[('dropped', c['rule'])] += 1
                continue
            mined_rows.append(c)
        mined_keys = {c['key'] for c in lines(DPO / run / 'mined.jsonl')}
        scen = {r['id']: r for r in lines(DPO / scen_file)}
        skip = redo(run)
        log = {x['key']: x for x in lines(DPO / run / 'rollout_log.jsonl')}
        for p in lines(DPO / run / 'points.jsonl'):
            e = log.get(stream_key(p['stream_text']))
            key = f"{p['session_id']}|{p['index']}"
            if p['session_id'] in skip:
                continue
            act = (e['raw'] or {}).get('action') if e else None
            right_idle = act == 'idle' and worth_review(p['stream_text'], p.get('trigger', ''))
            if e and e['executed'] and (act in ('delegate', 'respond', 'skip') or right_idle) \
                    and key not in mined_keys and key not in used:
                anchors.append({'key': key, 'split': scen.get(p['session_id'], {}).get('split', 'train'),
                                'stream_text': p['stream_text'], 'model': e['raw']})
    # no single rule may make up more than RULE_CAP of all pairs (the hand pairs count in the total)
    by_rule = {}
    for c in mined_rows:
        by_rule.setdefault(c['rule'], []).append(c)
    total = len(rows) + len(mined_rows)
    for rule, cs in sorted(by_rule.items()):
        random.Random(1).shuffle(cs)
        cap = int(RULE_CAP * total)
        if len(cs) > cap:
            why[('capped', rule)] += len(cs) - cap
        for c in cs[:cap]:
            pair(c, c['chosen'], c['raw'], f"mined:{c['rule']}")
    seen, uniq = set(), []
    for a in anchors:
        if a['key'] not in used and a['key'] not in seen:
            seen.add(a['key'])
            uniq.append(a)
    random.Random(0).shuffle(uniq)
    n_pairs = len(rows)
    want = round(n_pairs * ANCHOR_SHARE / (1 - ANCHOR_SHARE))
    idle = [a for a in uniq if a['model'].get('action') == 'idle']
    acts = [a for a in uniq if a['model'].get('action') != 'idle']
    k = min(len(idle), round(want * IDLE_ANCHOR_SHARE))  # quiet-where-right anchors guard against over-acting
    picked = idle[:k] + acts[:want - k]
    rows += [{**_row(a, a['model'], None, 'anchor'), 'source': 'anchor:' + a['model']['action']} for a in picked]
    streams.update({a['key']: a['stream_text'] for a in picked})
    for split in ('train', 'eval'):
        (DPO / f'dpo2_{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n'
                                                         for r in rows if r['split'] == split))
    ev = []
    for r in rows:
        if r['split'] == 'eval':
            sid, idx = r['id'].split('|')
            ev.append({'point_id': f'{sid}:{idx}', 'session_id': sid, 'stream_text': streams[r['id']],
                       'gold': json.loads(r['chosen']), 'condition': {}, 'source': r['source']})
    (DPO / 'dpo2_eval_rows.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in ev))
    kinds = Counter((r['split'], r['kind']) for r in rows)
    report = {'rows': {f'{a}/{b}': n for (a, b), n in sorted(kinds.items())},
              'pairs_by_source': dict(Counter(r['source'] for r in rows if r['kind'] == 'pair').most_common()),
              'pairs_by_mistake': {f'{s} {m}': n for (s, m), n in why.most_common()},
              'anchors': dict(Counter(r['source'] for r in rows if r['kind'] == 'anchor')),
              'anchors_available': len(uniq)}
    (DPO / 'build2_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    raise SystemExit(items2_cmd() if cmd == 'items2' else pairs_cmd() if cmd == 'pairs' else print(__doc__))
