"""v4 SFT mix (plan 2026-11-26 Task 8)."""
import json

from app.schema import SYSTEM_PROMPT_V3, SYSTEM_PROMPT_V4
from app.synth import build_v4 as B


def _stream(text, state='paused', prior=False):
    s = f'<stream_event index=0 t+0ms source=user state=active revised=false>\n{text}\n</stream_event>\n'
    if prior:
        s += '<assistant_action after=0>{"action": "backchannel", "emotion": "joy", "level": 2, "text": "ha"}</assistant_action>\n'
    if state == 'paused':
        s += '<stream_event index=1 t+2000ms source=user state=paused revised=false>\n\n</stream_event>\n'
    return s + f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>'


def _pt(i, action, text='it was fine.', **kw):
    return {'point_id': f'p{i}', 'session_id': f's{i}', 'stream_text': _stream(text, **kw), 'action': action}


def _bc(emo):
    return {'action': 'backchannel', 'emotion': emo, 'level': 2, 'text': 'oh wow'}


def test_replay_streams_identical_prompt_v4():
    row = {'id': 'x', 'kind': 'interaction', 'tag': 't', 'messages': [
        {'role': 'system', 'content': SYSTEM_PROMPT_V3}, {'role': 'user', 'content': 'STREAM'},
        {'role': 'assistant', 'content': '{"action": "idle"}'}]}
    out = B.rewrap_v4(row)
    assert out['messages'][0]['content'] == SYSTEM_PROMPT_V4
    assert out['messages'][1:] == row['messages'][1:]
    assert row['messages'][0]['content'] == SYSTEM_PROMPT_V3  # input untouched


def test_mix_counts():
    pts = [_pt(i, _bc('joy')) for i in range(60)] + [_pt(100 + i, _bc('anger')) for i in range(20)]
    pts += [_pt(200 + i, _bc('disgust')) for i in range(20)]
    pts += [_pt(300 + i, {'action': 'idle'}, prior=True) for i in range(40)]
    pts += [_pt(400 + i, {'action': 'idle'}, text='and then she', state='paused') for i in range(40)]
    pts += [_pt(500 + i, {'action': 'idle'}) for i in range(100)]
    sel = B.select_points(pts, seed=1)
    react = [p for p in sel if p['action']['action'] == 'backchannel']
    idle = [p for p in sel if p['action']['action'] == 'idle']
    emos = {e: sum(p['action']['emotion'] == e for p in react) for e in ('joy', 'anger', 'disgust')}
    assert emos['anger'] == 20 and emos['disgust'] == 20  # uncapped emotions kept whole
    assert emos['joy'] == round(round(40 / 0.52) * 0.24)  # joy capped
    assert len(idle) == len(react)
    assert sum(B.idle_bucket(p['stream_text']) == 'after_reaction' for p in idle) >= round(len(react) * 0.25)  # missing buckets are filled from the rest
    assert B.select_points(pts, seed=1) == sel  # deterministic


def test_eval_disjoint_texts():
    train = [_pt(1, _bc('joy')), _pt(2, _bc('joy'))]
    eval_ = [_pt(3, _bc('joy'))]
    text_of = {'s1': 'Why did the chicken cross?', 's2': 'Another joke.', 's3': 'why did the CHICKEN cross'}
    kept, dropped = B.drop_eval_texts(train, eval_, text_of)
    assert [p['point_id'] for p in kept] == ['p2'] and dropped == 1


def test_chat_row_v4():
    row = B.chat_row(_pt(1, {'level': 2, 'text': 'oh wow', 'action': 'backchannel', 'emotion': 'joy'}), 'interaction')
    assert row['messages'][0]['content'] == SYSTEM_PROMPT_V4
    assert list(json.loads(row['messages'][-1]['content'])) == ['action', 'emotion', 'level', 'text']


def _ev(i, text, state='active'):
    return f'<stream_event index={i} t+0ms source=user state={state} revised=false>\n{text}\n</stream_event>\n'


def test_shrink_stream_drops_oldest_unpinned_keeps_priors_and_text():
    prior = '<assistant_action after=4>{"action": "idle"}</assistant_action>\n'
    tail = '<current_text>\na b c d e f\n</current_text>\n<PREDICT_THIS_ACTION>'
    s = ''.join(_ev(i, t) for i, t in enumerate('abcde')) + prior + _ev(5, 'f') + tail
    out = B.shrink_stream(s, pin_first=3)
    assert 'index=3 ' not in out and all(f'index={i} ' in out for i in (0, 1, 2, 4, 5))
    assert out.endswith(tail) and prior in out
    assert B.shrink_stream(out, pin_first=3).count('<stream_event') == 4


def test_fit_stream_until_it_fits():
    s = ''.join(_ev(i, 'x' * 10) for i in range(8)) + '<current_text>\nx\n</current_text>\n<PREDICT_THIS_ACTION>'
    out = B.fit_stream(s, fits=lambda t: t.count('<stream_event') <= 5)
    assert out.count('<stream_event') == 5 and 'index=0 ' in out and 'index=7 ' in out
    assert B.fit_stream(s, fits=lambda t: True) == s
