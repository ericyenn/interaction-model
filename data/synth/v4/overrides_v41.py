"""v4.1: apply review overrides (review/chunk_*.changes.jsonl) to one run via the real replay path.
Usage (from backend/): python ../data/synth/v4/overrides_v41.py RUN SCENARIOS MAX_ITEMS"""
import json, sys, collections, shutil
from pathlib import Path
import app.synth.batch_labeler as BL
from app.synth.checks import check_point
from app.synth import build
RUN, SCEN, MAXI = sys.argv[1], sys.argv[2], sys.argv[3]
V4 = Path('../data/synth/v4'); LOG = V4 / RUN / 'rounds' / 'answers.jsonl'
items = json.loads((V4 / 'review/items.json').read_text())
ov = {}
for f in sorted((V4 / 'review').glob('chunk_*.changes.jsonl')):
    for l in f.read_text().splitlines():
        if l.strip():
            c = json.loads(l); run, sid, idx = items[c['n']]['key'].split('|')
            if run == RUN: ov[(sid, int(idx))] = c['action']
bak = LOG.with_suffix('.before_v41.jsonl')
if not bak.exists(): shutil.copy(LOG, bak)
new, stats = {}, collections.Counter()
orig = BL._replay
def patched(run, sid, point, state):
    entry = state.stored.get((sid, point.index))
    if entry is None:
        stats['missing'] += 1; return False
    a, sha = entry['action'], BL._sha(point.stream_text)
    if (sid, point.index) in ov:
        a = ov[(sid, point.index)]; stats['override'] += 1
    if sha != entry['stream_sha']:
        stats['rehashed'] += 1
    if a.get('action') == 'backchannel' and check_point(point.stream_text, a, version='v4'):
        a = {'action': 'idle'}; stats['invalid->idle'] += 1
    entry = {**entry, 'action': a, 'stream_sha': sha}
    state.stored[(sid, point.index)] = entry; new[(sid, point.index)] = entry
    return orig(run, sid, point, state)
BL._replay = patched
sys.argv = ['build', 'generate', '--step', '--resume', '--ask-mode', 'boundary', '--version', 'v4',
            '--scenarios', f'../data/synth/v4/{SCEN}', '--out-dir', f'../data/synth/v4/{RUN}',
            '--max-items', MAXI, '--profile', 'calibrated']
try:
    build.main()
finally:
    old = [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]
    out = [new.get((e['session_id'], e['index']), e) for e in old]
    LOG.write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in out))
    print(RUN, 'overrides for run', len(ov), dict(stats), 'replayed', len(new), 'of', len(old))
