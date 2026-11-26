"""v3 checks: delegate task, skip/respond must name an open delegate, respond needs its result; review flag."""

from app.synth.checks import check_point
from app.synth.review import review_flag


def ev(i, text, state='active', source='user', tool_id=None):
    attrs = f'index={i} t+500ms source={source} state={state} revised=false' + (f' tool_id={tool_id}' if tool_id else '')
    return f'<stream_event {attrs}>\n{text}\n</stream_event>'


def act(after, body):
    return f'<assistant_action after={after}>{body}</assistant_action>'


def stream(*items, text='what year did abbey road come out?'):
    return '\n'.join(items) + f'\n<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>'


DEL0 = act(0, '{"action": "delegate", "task": "Abbey Road release year", "id": "lookup_0"}')
Q = ev(0, 'what year did abbey road come out?')
RESULT = ev(1, 'Abbey Road was released in 1969.', source='tool', tool_id='lookup_0')
PAUSED = ev(2, '', state='paused')


def test_delegate_task_rules():
    s = stream(Q)
    assert check_point(s, {'action': 'delegate', 'task': 'Abbey Road release year'}) == []
    assert any('at least 3 words' in p for p in check_point(s, {'action': 'delegate', 'task': 'abbey'}))
    assert any('extra keys' in p for p in check_point(s, {'action': 'delegate', 'task': 'Abbey Road release year', 'tool': 'lookup'}))


def test_unknown_source_is_a_problem():
    s = stream(Q, DEL0, RESULT, PAUSED)
    assert any('not the id' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_7', 'text': 'here you go'}))
    assert any('not the id' in p for p in check_point(s, {'action': 'skip', 'source': 'lookup_7', 'reason': 'x y'}))


def test_respond_needs_the_result():
    s = stream(Q, DEL0, PAUSED)
    assert any('before its result' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'here you go'}))
    assert check_point(s, {'action': 'skip', 'source': 'lookup_0', 'reason': 'user answered it'}) == []  # pending skip is fine


def test_no_second_respond_or_skip():
    done = act(2, '{"action": "respond", "source": "lookup_0"}')
    s = stream(Q, DEL0, RESULT, PAUSED, done)
    assert any('already' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'here you go'}))
    assert any('already' in p for p in check_point(s, {'action': 'skip', 'source': 'lookup_0', 'reason': 'late'}))


def test_respond_while_active_passes_checks_but_is_flagged():
    s = stream(Q, DEL0, RESULT)
    a = {'action': 'respond', 'source': 'lookup_0', 'text': 'here you go'}
    assert check_point(s, a) == []
    assert review_flag(s, a) == 'respond_while_active'
    assert review_flag(stream(Q, DEL0, RESULT, PAUSED), a) == ''


def test_integrate_and_old_shapes_are_unknown_or_incomplete():
    s = stream(Q, DEL0, RESULT, PAUSED)
    assert check_point(s, {'action': 'integrate', 'text': 'x', 'source': 'lookup_0'}) == ["unknown action 'integrate'"]
    assert any('missing keys' in p for p in check_point(s, {'action': 'respond', 'text': 'hi'}))
    assert any('missing keys' in p for p in check_point(s, {'action': 'skip', 'reason': 'r'}))


def test_skip_needs_reason():
    s = stream(Q, DEL0, RESULT, PAUSED)
    assert any('reason' in p for p in check_point(s, {'action': 'skip', 'source': 'lookup_0', 'reason': ' '}))
