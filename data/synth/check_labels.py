"""Check a labels file against its round file with the pipeline's own checks.

Run from backend/:  uv run python ../data/synth/check_labels.py ROUND.jsonl ROUND.labels.jsonl [--version v4]
(default: the v3 rules; --version v4 adds backchannel and its checks)
Prints FAIL/MISSING lines and a summary; exit code 1 when anything is wrong.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))  # run from anywhere
from collections import Counter

from app.schema import parse_action
from app.synth.checks import check_point

args = [a for a in sys.argv[1:] if a != '--version' and a not in ('v3', 'v4')]
VERSION = sys.argv[sys.argv.index('--version') + 1] if '--version' in sys.argv else 'v3'
rnd = [json.loads(l) for l in open(args[0]) if l.strip()]
labs = {}
for l in open(args[1]):
    if l.strip():
        r = json.loads(l)
        labs[r['point_id']] = r['action']
bad = 0
for r in rnd:
    a = labs.get(r['point_id'])
    if a is None:
        print('MISSING', r['point_id']); bad += 1; continue
    act = parse_action(json.dumps(a), VERSION) if isinstance(a, dict) else parse_action(a, VERSION)
    probs = check_point(r['stream_text'], act, VERSION) if act else ['unparseable']
    if probs:
        print('FAIL', r['point_id'], json.dumps(a)[:150], probs); bad += 1
extra = set(labs) - {r['point_id'] for r in rnd}
if extra:
    print('EXTRA ids', len(extra)); bad += 1
print(len(rnd), 'rows,', bad, 'problems;', dict(Counter((labs.get(r['point_id']) or {}).get('action') for r in rnd)))
sys.exit(1 if bad else 0)
