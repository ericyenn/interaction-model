"""Compact view of a round (or shard) file for labelers: only what decides the action.

Run from backend/:  PYTHONDONTWRITEBYTECODE=1 $HOME/.im-venv/bin/python ../data/synth/label_view.py ROUND.jsonl [START END]
Per row: point_id, any `problem` from a rejected earlier label, the latest user state (typing / PAUSED), the last 3
events, earlier assistant actions (delegate lines carry their id), every tool result (tool_id + text), and the
full current text. Labels are still checked against the full stream by check_labels.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))  # run from anywhere

from app.synth.checks import current_text_of
from app.synth.review import _parse as review_parse, _render_event

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(rows))
for n, r in enumerate(rows[a:b], a):
    s = r['stream_text']
    events, actions = review_parse(s)
    users = [e for e in events if e['source'] == 'user']
    state = 'PAUSED' if users and users[-1]['state'] == 'paused' else 'typing'
    tools = [e for e in events if e['source'] == 'tool']
    print(f'#{n} {r["point_id"]}' + (f'  PROBLEM: {r["problem"]}' if r.get('problem') else ''))
    print(f'  state: {state}')
    print('  last events: ' + ' | '.join(_render_event(e) for e in events[-3:]))
    if actions:
        print('  prior actions: ' + ' ; '.join(f'after {aft}: {json.dumps(o, ensure_ascii=False)}' for aft, o in actions))
    for t in tools:
        print(f'  RESULT {t["tool_id"]}: {t["text"]}')
    print('  text: ' + current_text_of(s).replace('\n', ' / '))
