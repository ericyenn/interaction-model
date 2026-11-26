"""v3b: put the written replies onto the respond labels -> run/points_v3b.jsonl (run from backend/; no spend).

Every other label is copied unchanged. All rows are restamped with the current v3 contract fingerprint and teacher
rules hash (the prompt and rules gained the reply section; streams are byte-identical). Refuses if any respond lacks a
reply or any reply fails check_point.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.contract import contract_fingerprint  # noqa: E402
from app.synth.checks import check_point  # noqa: E402
from app.synth.labeler import TEACHER_RULES_HASH  # noqa: E402

RUN = ROOT / 'data' / 'synth' / 'v3' / 'run'
replies = {r['point_id']: r['text'] for r in map(json.loads, (RUN / 'replies' / 'replies.jsonl').read_text().splitlines())}
out, bad, n = [], [], 0
for p in map(json.loads, (RUN / 'points.jsonl').read_text().splitlines()):
    if p['action'].get('action') == 'respond' and not p.get('excluded'):
        text = replies.get(p['point_id'])
        action = {'action': 'respond', 'source': p['action']['source'], 'text': text}
        problems = ['no reply written'] if text is None else check_point(p['stream_text'], action)
        if problems:
            bad.append((p['point_id'], problems))
        p['action'] = action
        n += 1
    p['contract_fingerprint'], p['rules_hash'] = contract_fingerprint('v3'), TEACHER_RULES_HASH
    out.append(p)
if bad:
    for pid, pr in bad[:20]:
        print('PROBLEM', pid, pr)
    sys.exit(f'{len(bad)} respond labels have problems; nothing written')
(RUN / 'points_v3b.jsonl').write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in out))
print(f'{n} responds with replies, {len(out)} points -> points_v3b.jsonl')
