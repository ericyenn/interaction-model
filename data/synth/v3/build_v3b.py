"""Build the v3b SFT (respond with reply text) train/eval files (run from backend/; no network, no spend).

  uv run python ../data/synth/v3/build_v3b.py

- interaction rows: data/synth/v3/run/points.jsonl (reviewed: all flagged labels ok; personal-fact sessions excluded)
- replay: 600 v2 idle/mark rows from data/synth/prepared (reuse_rows filters and re-wraps them in the v3 prompt)
- general: 500 rows taken (seeded) from the general rows already in data/synth/sft_train.jsonl (HuggingFaceH4/no_robots)
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.build import build_sft, real_stream_counter  # noqa: E402

D = ROOT / 'data' / 'synth'
OLD_GENERAL = [r for r in map(json.loads, (D / 'sft_train.jsonl').read_text().splitlines()) if r.get('kind') == 'general']


def general_loader(n: int, seed: int) -> list[dict]:
    rows = list(OLD_GENERAL)
    random.Random(seed).shuffle(rows)
    return [{'messages': r['messages']} for r in rows[:n]]


res = build_sft(D / 'v3' / 'run' / 'points_v3b.jsonl', None, D / 'sft_v3b_train.jsonl', D / 'sft_v3b_eval.jsonl', seed=0,
                general_loader=general_loader, tags_path=D / 'v3' / 'run' / 'scenario_tags.json',
                token_counter=real_stream_counter(), out_eval_rows=D / 'sft_v3b_eval_rows.jsonl',
                reuse_points=D / 'prepared' / 'merged_points.jsonl', reuse_tags=D / 'prepared' / 'merged_scenario_tags.json',
                reuse_n=600, general_n=500)
# Drop rows the real tokenizer puts over the app's prompt cap (found by check_lengths*.py, which need the tokenizer: over_cap.json for v3, over_cap_v3b.json for v3b).
over = set(json.loads((D / 'v3' / 'over_cap.json').read_text())['ids']) | set(json.loads((D / 'v3' / 'over_cap_v3b.json').read_text())['ids'])
for name in ('sft_v3b_train.jsonl', 'sft_v3b_eval.jsonl'):
    rows = (D / name).read_text().splitlines()
    kept = [l for l in rows if json.loads(l).get('id') not in over]
    (D / name).write_text(''.join(l + '\n' for l in kept))
    res[f'dropped_over_cap_{name}'] = len(rows) - len(kept)
rows = (D / 'sft_v3b_eval_rows.jsonl').read_text().splitlines()
(D / 'sft_v3b_eval_rows.jsonl').write_text(''.join(l + '\n' for l in rows if json.loads(l)['point_id'] not in over))
(D / 'v3' / 'build_report_v3b.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ('dropped_over_cap_sft_v3b_train.jsonl', 'n_interaction', 'n_grid', 'grid_per_action', 'grid_holds', 'n_reused',
                                      'reused_per_action', 'n_general', 'n_eval_synthetic', 'tokens', 'warnings')}, indent=1))
