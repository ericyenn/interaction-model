"""Free Tinker checkpoint storage (free tier limit) so a stopped SFT run can resume. Dry run by default.

  cd backend && uv run python ../data/synth/clean_checkpoints.py            # list what would be deleted
  cd backend && uv run python ../data/synth/clean_checkpoints.py --delete   # delete it (irreversible)

Keeps: sft_v3b's final checkpoints (the v4 run's starting point, and the sampler weights the app serves) and the
latest checkpoint of every in-progress run listed in data/synth/runs/*/checkpoints.jsonl that has no final yet.
Everything else in your Tinker account is deleted (older runs' checkpoints included).
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')  # the key stays in the environment; nothing here prints it
import tinker  # noqa: E402

KEEP = {'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final',
        'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/sampler_weights/final'}
for f in (ROOT / 'data' / 'synth' / 'runs').glob('*/checkpoints.jsonl'):
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if rows and rows[-1].get('name') != 'final':
        KEEP.add(rows[-1]['state_path'])

rest = tinker.ServiceClient(api_key=os.environ['TINKER_API_KEY']).create_rest_client()
runs, offset = [], 0
while True:
    page = rest.list_training_runs(limit=100, offset=offset).result()
    runs += page.training_runs
    if len(page.training_runs) < 100:
        break
    offset += 100
doomed, kept, total = [], [], 0
for run in runs:
    for c in rest.list_checkpoints(run.training_run_id).result().checkpoints:
        (kept if c.tinker_path in KEEP else doomed).append(c)
        total += c.size_bytes or 0
gb = lambda cs: sum(c.size_bytes or 0 for c in cs) / 1e9  # noqa: E731
print(f'{len(runs)} runs; keep {len(kept)} checkpoints ({gb(kept):.2f} GB), delete {len(doomed)} ({gb(doomed):.2f} GB)')
for c in kept:
    print('  KEEP  ', c.tinker_path)
for c in doomed:
    print('  DELETE', c.tinker_path)
missing = KEEP - {c.tinker_path for c in kept}
if missing:
    print('WARNING: checkpoints to keep were not found:', sorted(missing))
if '--delete' not in sys.argv:
    print('dry run: nothing deleted; rerun with --delete')
    sys.exit(0)
for c in doomed:
    rest.delete_checkpoint_from_tinker_path(c.tinker_path).result()
print(f'deleted {len(doomed)} checkpoints')
