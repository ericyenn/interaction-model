"""Find the round-2 sessions whose rollout broke (a failed request recorded as no action) and write
rollout2/redo_sessions.json and scenarios_dpo2b.jsonl (those sessions, to roll out again). Free; run from backend/.

  uv run python ../data/synth/dpo/prepare_redo.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.dpo.rollout import stream_key  # noqa: E402

DPO = Path(__file__).resolve().parent


def main():
    run = DPO / 'rollout2'
    log = {}
    for l in (run / 'rollout_log.jsonl').read_text().splitlines():
        if l.strip():
            x = json.loads(l)
            log[x['key']] = x
    broken = set()
    for l in (run / 'points.jsonl').read_text().splitlines():
        if not l.strip():
            continue
        p = json.loads(l)
        e = log.get(stream_key(p['stream_text']))
        if e and e['raw'] is None and any(not pr.startswith('no action') for pr in e['problems']):
            broken.add(p['session_id'])
    scen = [json.loads(l) for l in (DPO / 'scenarios_dpo2.jsonl').read_text().splitlines() if l.strip()]
    redo = [r for r in scen if r['id'] in broken]
    (run / 'redo_sessions.json').write_text(json.dumps(sorted(broken)))
    (DPO / 'scenarios_dpo2b.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in redo))
    print(f'{len(broken)} broken sessions -> scenarios_dpo2b.jsonl', dict(Counter(r['factors']['group'] for r in redo)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
