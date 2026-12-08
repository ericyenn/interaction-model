"""v3 simulator: delegate ids in issue order, scripts matched on `task`, a skip cancels a pending lookup."""

import random

from app.contract import contract_fingerprint
from app.synth.points import SessionRun, ToolScript


def burst(text, start, step=0.2):
    return [(start + step * (i + 1), text[:i + 1]) for i in range(len(text))]


A = 'what year did abbey road come out? '
B = A + 'and how tall is the eiffel tower? '
KEYS = burst(A, 0.0) + [(20.0 + 0.2 * (i + 1), B[:len(A) + i + 1]) for i in range(len(B) - len(A))] + [(60.0, B + 'ok done. ')]
ABBEY = ToolScript('abbey road', 'Abbey Road was released in 1969.', 'lookup_ready', 3.0)
EIFFEL = ToolScript('eiffel', 'The Eiffel Tower is 330 m tall.', 'lookup_ready', 3.0)


def drive(labeler, tools, seed=0):
    run = SessionRun('s', KEYS, random.Random(seed), tools, latency_s=(1.0, 1.0), version='v3')
    while (p := run.next_point()) is not None:
        run.answer(labeler(p))
    return run.points


def first_time(cond):
    state = {'done': False}

    def f(p):
        if not state['done'] and cond(p):
            state['done'] = True
            return True
        return False
    return f


def test_v3_delegate_gets_id_and_result():
    once = first_time(lambda p: 'abbey road' in p.stream_text)
    pts = drive(lambda p: {'action': 'delegate', 'task': 'Abbey Road album release year'} if once(p) else {'action': 'idle'},
                [ABBEY])
    later = [p.stream_text for p in pts if 'source=tool' in p.stream_text]
    assert later, 'the scripted result never arrived'
    assert 'tool_id=lookup_0>' in later[0] and 'status=' not in later[0]
    assert '"task": "Abbey Road album release year", "id": "lookup_0"' in later[0]


def test_v3_skip_pending_cancels_result():
    d = first_time(lambda p: 'abbey road' in p.stream_text)
    s = first_time(lambda p: '"id": "lookup_0"' in p.stream_text and 'source=tool' not in p.stream_text)

    def lab(p):
        if d(p):
            return {'action': 'delegate', 'task': 'Abbey Road album release year'}
        if s(p):
            return {'action': 'skip', 'source': 'lookup_0', 'reason': 'user moved on'}
        return {'action': 'idle'}
    slow = ToolScript('abbey road', 'Abbey Road was released in 1969.', 'lookup_ready', 15.0)
    pts = drive(lab, [slow])
    assert any('"action": "skip"' in p.stream_text for p in pts)
    assert not any('source=tool' in p.stream_text for p in pts)


def test_v3_two_delegates_skip_one():
    da = first_time(lambda p: 'abbey road' in p.stream_text)
    db = first_time(lambda p: 'eiffel' in p.stream_text)
    sk = first_time(lambda p: '"id": "lookup_1"' in p.stream_text)

    def lab(p):
        if da(p):
            return {'action': 'delegate', 'task': 'Abbey Road album release year'}
        if db(p):
            return {'action': 'delegate', 'task': 'height of the Eiffel Tower'}
        if sk(p) and 'tool_id=lookup_0' not in p.stream_text:
            return {'action': 'skip', 'source': 'lookup_0', 'reason': 'no longer needed'}
        return {'action': 'idle'}
    slow_a = ToolScript('abbey road', 'Abbey Road was released in 1969.', 'lookup_ready', 30.0)
    pts = drive(lab, [slow_a, EIFFEL])
    text = pts[-1].stream_text
    assert '"id": "lookup_1"' in text and 'tool_id=lookup_1>' in text
    assert 'tool_id=lookup_0>' not in text


def test_v3_fingerprint_differs_from_v2():
    assert contract_fingerprint('v3') != contract_fingerprint()
    assert contract_fingerprint() == contract_fingerprint('v2')


def test_respond_also_says_every_other_ready_result_like_the_app():
    da = first_time(lambda p: 'abbey road' in p.stream_text)
    db = first_time(lambda p: 'eiffel' in p.stream_text)
    sp = first_time(lambda p: 'tool_id=lookup_0>' in p.stream_text and 'tool_id=lookup_1>' in p.stream_text)

    def lab(p):
        if da(p):
            return {'action': 'delegate', 'task': 'Abbey Road album release year'}
        if db(p):
            return {'action': 'delegate', 'task': 'height of the Eiffel Tower'}
        if sp(p):
            return {'action': 'respond', 'source': 'lookup_0', 'text': 'abbey road came out in 1969'}
        return {'action': 'idle'}
    slow_a = ToolScript('abbey road', 'Abbey Road was released in 1969.', 'lookup_ready', 25.0)
    text = drive(lab, [slow_a, EIFFEL], )[-1].stream_text
    assert '{"action": "respond", "source": "lookup_0"}' in text
    assert '{"action": "respond", "source": "lookup_1"}' in text  # said in the same breath, as the app does
