"""v3b: respond carries the model's reply; earlier-action lines keep the old shape; replies are grounded."""

import random

from app.model_schema import Event, PriorAction
from app.schema import canonical_action, parse_action, system_prompt
from app.stream import _render
from app.synth.checks import check_point, ungrounded_terms
from app.synth.labeler import TEACHER_RULES
from app.synth.points import SessionRun, ToolScript
from app.synth.review import review_flag

R = {'action': 'respond', 'source': 'lookup_0', 'text': 'abbey road came out in 1969, so it fits your 60s section'}


def test_schema_requires_text():
    assert list(canonical_action(R, 'v3')) == ['action', 'source', 'text']
    assert parse_action('{"action": "respond", "source": "lookup_0", "text": "yep, 1969"}', 'v3')
    assert parse_action('{"action": "respond", "source": "lookup_0"}', 'v3') is None


def test_prompt_and_rules_describe_the_reply():
    p = system_prompt('v3')
    assert '{"action": "respond", "source": <delegate id>, "text":' in p
    for s in (p, TEACHER_RULES):
        assert 'under 300 characters' in s and 'only facts from' in s


def test_earlier_respond_lines_keep_the_old_shape():
    ev = [Event(index=0, t_ms=0, source='user', state='paused', text='what year did abbey road come out?'),
          Event(index=1, t_ms=5, source='tool', state='active', text='1969.', tool_id='lookup_0')]
    with_text = _render(ev, [PriorAction(1, R)], 'v3')
    without = _render(ev, [PriorAction(1, {'action': 'respond', 'source': 'lookup_0'})], 'v3')
    assert with_text == without and '"text"' not in with_text


def test_simulated_streams_are_unchanged_by_reply_text():
    def burst(t, s=0.0):
        return [(s + 0.2 * (i + 1), t[:i + 1]) for i in range(len(t))]
    text = 'what year did abbey road come out? '
    keys = burst(text) + [(30.0, text + 'ok cool thanks ')]

    def run(reply):
        sr = SessionRun('s', keys, random.Random(0), [ToolScript('abbey', 'Abbey Road came out in 1969.', 'lookup_ready', 1.0)],
                        latency_s=(1.0, 1.0))
        state = {'d': False, 'r': False}
        while (p := sr.next_point()) is not None:
            if not state['d']:
                state['d'] = True
                sr.answer({'action': 'delegate', 'task': 'Abbey Road release year'})
            elif 'source=tool' in p.stream_text and not state['r']:
                state['r'] = True
                sr.answer({'action': 'respond', 'source': 'lookup_0', 'text': reply})
            else:
                sr.answer({'action': 'idle'})
        return [p.stream_text for p in sr.points]
    a, b = run('yep, 1969'), run('abbey road came out in 1969, perfect for the playlist')
    assert a == b and any('"action": "respond"' in x for x in a) and not any('"text"' in x for x in a)


def stream(result, text, state='paused'):
    return ('<stream_event index=0 t+0ms source=user state=active revised=false>\n' + text + '\n</stream_event>\n'
            '<assistant_action after=0>{"action": "delegate", "task": "Abbey Road release year", "id": "lookup_0"}</assistant_action>\n'
            '<stream_event index=1 t+5ms source=tool state=active revised=false tool_id=lookup_0>\n' + result + '\n</stream_event>\n'
            f'<stream_event index=2 t+1800ms source=user state={state} revised=false>\n\n</stream_event>\n'
            f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>')


def test_grounding():
    res = 'Abbey Road was released in September 1969.'
    user = 'need it for the playlist. what year did abbey road come out?'
    assert ungrounded_terms('Oh, yep: Abbey Road came out in 1969, perfect for the playlist.', res, user) == []
    assert ungrounded_terms('It came out in 1971.', res, user) == ['1971']
    assert ungrounded_terms('It was released by Paul McCartney in 1969.', res, user) == ['Paul', 'McCartney']
    assert ungrounded_terms('It was September 1969, so it fits.', res, user) == []


def test_checks_on_reply_text():
    s = stream('Abbey Road was released in September 1969.', 'what year did abbey road come out?')
    assert check_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'abbey road came out in 1969'}) == []
    assert any('ungrounded' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'it was 1971'}))
    assert any('300' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'x ' * 200}))
    assert any('missing keys' in p for p in check_point(s, {'action': 'respond', 'source': 'lookup_0'}))
    assert review_flag(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'it was 1971'}) == 'ungrounded_reply'
