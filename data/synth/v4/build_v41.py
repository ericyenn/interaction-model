"""v4.1 rebuild (relabeled runs + run_v5 gap batch + 123 unused v2 mark rows + acceptable-emotion eval gold).

Build the v4 SFT (backchannel) train/eval files (run from backend/; no network, no spend).

  uv run python ../data/synth/v4/build_v4.py

- v4 points: run_l2, run_v2, run_v3, run_v4 (flagged sessions excluded); selection per split by
  app.synth.build_v4.select_points (joy and fear capped, equal idle weighted towards holds)
- replay: every sft_v3b interaction train row, system prompt swapped for the v4 prompt (stream and target unchanged)
- general: 300 rows (seeded) from sft_v3b's general rows
- eval: the v4 eval selection + every sft_v3b eval row, re-wrapped the same way
Every interaction prompt is fitted to the app's 3,000-token cap with the real tokenizer (needs tinker_cookbook):
over-cap streams lose their oldest unpinned events, exactly as the live app's window does (the v4 prompt is longer
than v3's, so some replay rows that fit under v3 no longer do); a row whose current text alone cannot fit is dropped.
Writes data/synth/sft_v4_{train,eval,eval_rows}.jsonl and data/synth/v4/build_report_v41.json.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.schema import canonical_action  # noqa: E402
from app.synth.build_v4 import fit_stream, chat_row, drop_eval_texts, load_points, mix_report, rewrap_v4, select_points  # noqa: E402
from app.synth.evalset import condition_of  # noqa: E402

D, V4 = ROOT / 'data' / 'synth', Path(__file__).resolve().parent
GENERAL_N, SEED = 300, 0
meta = {}
for f in ('scenarios_run.jsonl', 'scenarios_v2.jsonl', 'scenarios_v3.jsonl', 'scenarios_v4.jsonl', 'scenarios_v5.jsonl'):
    for line in (V4 / f).read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            meta[s['id']] = s
points = load_points([V4 / r for r in ('run_l2', 'run_v2', 'run_v3', 'run_v4', 'run_v5')])
train_pts = [p for p in points if meta[p['session_id']]['split'] == 'train']
eval_pts = [p for p in points if meta[p['session_id']]['split'] == 'eval']
train_pts, dropped_dup = drop_eval_texts(train_pts, eval_pts, {k: v['text'] for k, v in meta.items()})
train_sel, eval_sel = select_points(train_pts, SEED), select_points(eval_pts, SEED)

v3b_train = [json.loads(l) for l in (D / 'sft_v3b_train.jsonl').read_text().splitlines()]
v3b_eval = [json.loads(l) for l in (D / 'sft_v3b_eval.jsonl').read_text().splitlines()]
general = [r for r in v3b_train if r['kind'] == 'general']
random.Random(SEED).shuffle(general)
train = [chat_row(p, 'interaction') for p in train_sel] + [rewrap_v4(r) for r in v3b_train if r['kind'] != 'general']
train += [{**r, 'replay': 'sft_v3b'} for r in general[:GENERAL_N]]
# marks regressed under v4: add the merged v2 mark points v3b never used (no eval session, no reused id)
_ids = {r['id'] for r in v3b_train}
_v3b_ev = [json.loads(l) for l in (D / 'sft_v3b_eval_rows.jsonl').read_text().splitlines()]
_ev_s, _ev_p = {r['session_id'] for r in _v3b_ev}, {r['point_id'] for r in _v3b_ev}
extra_marks = [p for p in (json.loads(l) for l in (D / 'prepared/merged_points.jsonl').read_text().splitlines() if l.strip())
               if p['action']['action'] == 'mark' and not p.get('excluded') and p['point_id'] not in _ids
               and p['session_id'] not in _ev_s and p['point_id'] not in _ev_p]
train += [chat_row(p, 'interaction', tag='v41_mark_replay') for p in extra_marks]
ACCEPT = json.loads((V4 / 'eval_acceptable.json').read_text()) if (V4 / 'eval_acceptable.json').exists() else {}
evals = [chat_row(p, 'interaction_eval', gold=canonical_action(p['action'], 'v4'), session_kind='synthetic') for p in eval_sel]
evals += [rewrap_v4(r) for r in v3b_eval]
eval_rows = [{'point_id': p['point_id'], 'session_id': p['session_id'], 'stream_text': p['stream_text'],
              'gold': canonical_action(p['action'], 'v4'),
              'condition': condition_of(p.get('trigger', ''), p['stream_text'], p['action'], session_kind='synthetic'),
              'contract_fingerprint': p.get('contract_fingerprint'), 'rules_hash': p.get('rules_hash'),
              **({'acceptable': ACCEPT[p['point_id']]} if p['point_id'] in ACCEPT else {})} for p in eval_sel]
eval_rows += [json.loads(l) for l in (D / 'sft_v3b_eval_rows.jsonl').read_text().splitlines()]
from app.trained_policy import PromptTooLong, get_renderer, prompt_tokens  # noqa: E402

RENDERER = get_renderer('Qwen/Qwen3.6-35B-A3B')


def fits(stream: str) -> bool:
    try:
        prompt_tokens(RENDERER, stream, version='v4')
        return True
    except PromptTooLong:
        return False


def fitted(stream: str):
    try:
        out = fit_stream(stream, fits)
    except ValueError:
        return None
    return out


n_over, n_shrunk = {}, {}
for name, rows, key in (('sft_v41_train.jsonl', train, 'id'), ('sft_v41_eval.jsonl', evals, 'id'),
                        ('sft_v41_eval_rows.jsonl', eval_rows, 'point_id')):
    kept, shrunk = [], 0
    for r in rows:
        if name == 'sft_v41_eval_rows.jsonl':
            new = fitted(r['stream_text'])
            if new is not None:
                shrunk += new != r['stream_text']
                kept.append({**r, 'stream_text': new})
        elif r['kind'] == 'general':
            kept.append(r)
        else:
            new = fitted(r['messages'][1]['content'])
            if new is not None:
                shrunk += new != r['messages'][1]['content']
                msgs = [dict(m) for m in r['messages']]
                msgs[1]['content'] = new
                kept.append({**r, 'messages': msgs})
    n_over[name], n_shrunk[name] = len(rows) - len(kept), shrunk
    random.Random(SEED).shuffle(kept) if name == 'sft_v41_train.jsonl' else None
    (D / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept))
ids = [r['id'] for r in train + evals]
assert len(ids) == len(set(ids)), 'duplicate row ids'
report = {'v4_points': len(points), 'train_pool': len(train_pts), 'eval_pool': len(eval_pts),
          'dropped_train_dup_eval_text': dropped_dup, 'v4_train_selected': mix_report([chat_row(p, 'x') for p in train_sel]),
          'v4_eval_selected': mix_report([chat_row(p, 'x') for p in eval_sel]),
          'train_total': mix_report(train), 'eval_total': mix_report(evals), 'general': min(GENERAL_N, len(general)), 'extra_marks': len(extra_marks),
          'dropped_over_cap': n_over, 'window_shrunk': n_shrunk}
(V4 / 'build_report_v41.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
