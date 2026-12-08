"""DPO review items and pairs (plan 2026-12-02)."""
import json

from app.synth.dpo.review import build_pairs, review_items
from app.synth.dpo.rollout import stream_key


def stream(text, state='active', extra=''):
    return (f'<stream_event index=0 t+0ms source=user state={state} revised=false>\n{text}\n</stream_event>\n{extra}'
            f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>')


IDLE = {'action': 'idle'}
BC = {'action': 'backchannel', 'emotion': 'fear', 'level': 2, 'text': 'oh no'}


def pt(sid, i, text, action=IDLE, state='active'):
    return {'session_id': sid, 'index': i, 'point_id': f'{sid}:{i}', 'stream_text': stream(text, state), 'action': action,
            'trigger': 'chunk'}


def log(p, raw, executed=True):
    return {'key': stream_key(p['stream_text']), 'raw': raw, 'executed': executed, 'problems': [], 'probs': {}}


def test_review_covers_every_action_and_idles_at_boundaries_only():
    pts = [pt('s', 0, 'we drove'), pt('s', 1, 'we drove home,'), pt('s', 2, 'we drove home, and', BC),
           pt('s', 3, 'we drove home, and then.', state='paused')]
    logs = [log(pts[0], IDLE), log(pts[1], IDLE), log(pts[2], BC), log(pts[3], IDLE)]
    items = review_items(pts, logs, splits={'s': 'train'})
    assert [i['key'].split('|')[1] for i in items] == ['1', '2', '3']  # mid-clause idle (0) is not reviewed
    assert items[1]['model'] == BC and items[0]['split'] == 'train'


def test_pairs_from_corrections_and_anchors_from_agreement():
    pts = [pt('s', i, f'line {i}.') for i in range(6)]
    logs = [log(p, IDLE) for p in pts]
    items = review_items(pts, logs, splits={'s': 'train'})
    corrections = {0: BC, 1: BC}  # two mistakes; four agreements
    rows = build_pairs(items, corrections, anchor_share=1 / 3, seed=0)
    pairs = [r for r in rows if r['rejected']]
    anchors = [r for r in rows if not r['rejected']]
    assert len(pairs) == 2 and len(anchors) == 1  # anchors are a third of the set
    assert json.loads(pairs[0]['chosen'])['action'] == 'backchannel' and json.loads(pairs[0]['rejected']) == IDLE
    assert pairs[0]['prompt'][0]['role'] == 'system' and pairs[0]['prompt'][1]['role'] == 'user'


def test_a_correction_equal_to_the_models_action_is_not_a_pair():
    p = pt('s', 0, 'line.', BC)
    items = review_items([p], [log(p, BC)], splits={'s': 'train'})
    rows = build_pairs(items, {0: BC}, anchor_share=1.0, seed=0)
    assert all(not r['rejected'] for r in rows)


def test_an_unparseable_model_action_gives_no_pair():
    p = pt('s', 0, 'line.')
    items = review_items([p], [{**log(p, None, executed=False), 'problems': ['no action']}], splits={'s': 'train'})
    assert build_pairs(items, {0: BC}, anchor_share=0, seed=0) == []


def test_eval_rows_use_the_correction_else_the_models_action_and_only_eval_sessions():
    from app.synth.dpo.review import eval_rows
    a, b = pt('e', 0, 'line.'), pt('t', 0, 'line.')
    items = review_items([a, b], [log(a, IDLE), log(b, IDLE)], splits={'e': 'eval', 't': 'train'})
    rows = eval_rows(items, {0: BC})
    assert [r['point_id'] for r in rows] == ['e:0'] and rows[0]['gold']['action'] == 'backchannel'
