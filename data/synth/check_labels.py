"""Check a labels file against its round file with the pipeline's own checks.

Run from backend/:  PYTHONDONTWRITEBYTECODE=1 $HOME/.im-venv/bin/python ../data/synth/check_labels.py ROUND.jsonl ROUND.labels.jsonl
(on your Mac: uv run python ... ; both use the v3 rules)
Prints FAIL/MISSING lines and a summary; exit code 1 when anything is wrong.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))  # run from anywhere
from collections import Counter

from app.schema import parse_action
from app.synth.checks import check_point

rnd = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
labs = {}
for l in open(sys.argv[2]):
    if l.strip():
        r = json.loads(l)
        labs[r['point_id']] = r['action']
bad = 0
for r in rnd:
    a = labs.get(r['point_id'])
    if a is None:
        print('MISSING', r['point_id']); bad += 1; continue
    act = parse_action(json.dumps(a), 'v3') if isinstance(a, dict) else parse_action(a, 'v3')
    probs = check_point(r['stream_text'], act) if act else ['unparseable']
    if probs:
        print('FAIL', r['point_id'], json.dumps(a)[:150], probs); bad += 1
extra = set(labs) - {r['point_id'] for r in rnd}
if extra:
    print('EXTRA ids', len(extra)); bad += 1
print(len(rnd), 'rows,', bad, 'problems;', dict(Counter((labs.get(r['point_id']) or {}).get('action') for r in rnd)))
sys.exit(1 if bad else 0)
