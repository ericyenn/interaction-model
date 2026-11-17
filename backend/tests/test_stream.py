import json
from pathlib import Path

import pytest

from app.contract import PIN_FIRST_EVENTS
from app.model_schema import Event, PriorAction, render_stream
from app.stream import StreamBuilder

FIXTURES = Path(__file__).parent / 'fixtures' / 'stream_samples.jsonl'


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1000


def builder():
    clock = Clock()
    return StreamBuilder(now=clock), clock


def user_events(sb):
    return [e for e in sb.to_json()['events'] if e['source'] == 'user']


def test_render_matches_a_training_row_byte_for_byte():
    rows = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    row = next(r for r in rows if r['tag'] == 'lookup_ready')
    chunks = [
        (747, "k-drama watch"), (706, "party invite. we're"), (338, 'doing a whole'),
        (409, 'seoul themed'), (589, 'night'), (573, 'is seoul actually the capital'),
        (639, 'of south'), (772, 'korea or is that busan lol'), (525, 'bring snacks,'),
        (616, "i'm making tteokbokki"),
    ]
    events = [Event(index=i, t_ms=t, source='user', state='active', revised=False, text=x)
              for i, (t, x) in enumerate(chunks)]
    events.append(Event(index=10, t_ms=339, source='tool', state='active', revised=False,
                        text='capital of South Korea: Seoul', tool_id='lookup_0', status='lookup_ready'))
    prior = [PriorAction(after_index=7, action={
        'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'capital of South Korea'}})]
    assert render_stream(events, prior) == row['messages'][1]['content']


def test_fixture_rows_cover_five_tags():
    assert len(FIXTURES.read_text().splitlines()) == 5


def test_append_is_a_new_active_chunk():
    sb, clock = builder()
    sb.observe('hello', True)
    clock.advance(400)
    sb.observe('hello there', True)
    events = user_events(sb)
    assert [e['text'] for e in events] == ['hello', 'there']
    assert all(e['state'] == 'active' and e['revised'] is False for e in events)
    assert [e['index'] for e in events] == [0, 1]
    assert [e['t_ms'] for e in events] == [0, 400]


def test_edit_of_last_chunk_is_a_revision():
    sb, _ = builder()
    sb.observe('hello', True)
    sb.observe('hello wor', True)
    sb.observe('hello world', True)
    events = user_events(sb)
    assert [e['text'] for e in events] == ['hello', 'wor', 'world']
    assert events[2]['revised'] is True
    assert events[1]['revised'] is False
    # A single-chunk stream revises that chunk with the full replacement text.
    sb2, _ = builder()
    sb2.observe('hello wor', True)
    sb2.observe('hello world', True)
    assert [(e['text'], e['revised']) for e in user_events(sb2)] == [('hello wor', False), ('hello world', True)]


def test_edit_elsewhere_restarts_the_stream():
    sb, _ = builder()
    sb.observe('hello', True)
    sb.observe('hello there', True)
    sb.observe('Hallo there', True)
    events = user_events(sb)
    assert len(events) == 1
    assert events[0]['text'] == 'Hallo there'
    assert events[0]['index'] == 0
    assert sb.to_json()['restarts'] == 1


def test_pause_is_one_event_per_quiet_period():
    sb, _ = builder()
    sb.observe('hello there', True)
    sb.observe('hello there', False)
    sb.observe('hello there', False)
    events = sb.to_json()['events']
    assert [e['state'] for e in events] == ['active', 'paused']
    sb.observe('hello there friend', True)
    sb.observe('hello there friend', False)
    assert [e['state'] for e in sb.to_json()['events']] == ['active', 'paused', 'active', 'paused']


def test_tool_result_event_carries_tool_id_and_status():
    sb, _ = builder()
    sb.observe('capital of france?', True)
    sb.add_tool_result('lookup_0', 'Paris')
    ev = sb.to_json()['events'][-1]
    assert ev['source'] == 'tool'
    assert ev['tool_id'] == 'lookup_0'
    assert ev['status'] == 'lookup_ready'
    assert ev['text'] == 'Paris'
    assert 'tool_id=lookup_0 status=lookup_ready' in sb.render(10_000)[0]


def test_record_action_attaches_after_last_event_and_ignores_idle():
    sb, _ = builder()
    sb.observe('hello', True)
    sb.record_action({'action': 'idle'})
    sb.record_action({'action': 'respond', 'text': 'hi'})
    text, dropped = sb.render(10_000)
    assert not dropped
    assert '<assistant_action after=0>{"action": "respond", "text": "hi"}</assistant_action>' in text
    assert text.count('<assistant_action') == 1


def test_truncation_drops_oldest_events_but_keeps_current_text():
    sb, _ = builder()
    for i in range(1, 8):
        sb.observe(' '.join(f'word{j}' for j in range(i)), True)
    full, dropped = sb.render(10_000)
    assert dropped is False
    text, dropped = sb.render(len(full) - 50)
    assert dropped is True
    assert len(text) <= len(full) - 50
    assert '<current_text>\nword0 word1 word2 word3 word4 word5 word6\n</current_text>' in text
    assert 'index=0 ' in text  # the first events are pinned
    assert 'index=3 ' not in text  # the oldest unpinned event goes first
    assert 'index=6 ' in text


def test_truncation_raises_when_current_text_alone_is_too_long():
    sb, _ = builder()
    sb.observe('hello there', True)
    with pytest.raises(ValueError, match='Document is longer than the model prompt limit'):
        sb.render(10)


def _fits(sb, budget):
    try:
        sb.render(budget)
    except ValueError:
        return False
    return True


def many_words(n):
    sb, _ = builder()
    for i in range(1, n + 1):
        sb.observe(' '.join(f'word{j}' for j in range(i)), True)
    return sb


def test_render_keeps_pinned_first_events_and_recent_events():
    sb = many_words(30)
    full, dropped = sb.render(10**9)
    assert dropped is False
    text, dropped = sb.render(len(full) // 2)
    assert dropped is True
    assert len(text) <= len(full) // 2
    for i in range(PIN_FIRST_EVENTS):
        assert f'index={i} ' in text
    assert 'index=29 ' in text and 'index=28 ' in text
    assert 'index=3 ' not in text and 'index=10 ' not in text


def test_current_text_is_always_complete_after_truncation():
    sb = many_words(30)
    document = ' '.join(f'word{j}' for j in range(30))
    full, _ = sb.render(10**9)
    for budget in (len(full) - 1, len(full) // 2, len(full) // 3):
        text, dropped = sb.render(budget)
        assert dropped is True
        assert f'<current_text>\n{document}\n</current_text>' in text


def test_too_long_only_when_the_document_alone_cannot_fit():
    sb = many_words(30)
    full, _ = sb.render(10**9)
    smallest = next(b for b in range(len(full)) if _fits(sb, b))
    text, dropped = sb.render(smallest)
    assert dropped is True
    assert '<stream_event' not in text  # even the pinned events went
    assert '<current_text>\n' + ' '.join(f'word{j}' for j in range(30)) + '\n</current_text>' in text
    with pytest.raises(ValueError, match='Document is longer than the model prompt limit'):
        sb.render(smallest - 1)


@pytest.mark.parametrize('paste_index', [0, 1])
def test_early_paste_is_dropped_when_the_document_alone_fits(paste_index):
    sb, _ = builder()
    text = ''
    if paste_index:
        text = 'Fix this. '
        sb.observe(text, False)
    document = text + ' '.join(f'w{i}' for i in range(1500))
    sb.observe(document, False)
    sb.observe(document + ' tail', True)
    document += ' tail'
    budget = len(document) + 200
    out, dropped = sb.render(budget)
    assert dropped is True and len(out) <= budget
    assert f'<current_text>\n{document}\n</current_text>' in out
    assert 'w700 w701' not in out.split('<current_text>')[0]


def test_one_huge_paste_is_never_truncated_and_raises_when_too_big():
    sb, _ = builder()
    sb.observe('Fix this. ', False)
    sb.observe('Fix this. ' + 'x' * 5000, True)
    full, dropped = sb.render(10**9)
    assert dropped is False
    with pytest.raises(ValueError, match='Document is longer than the model prompt limit'):
        sb.render(1000)


def test_json_round_trip_preserves_events():
    sb, clock = builder()
    sb.observe('hello', True)
    clock.advance(300)
    sb.observe('hello there', True)
    sb.record_action({'action': 'mark', 'kind': 'x', 'spans': ['there'], 'style': 'highlight'})
    sb.add_tool_result('lookup_0', 'Paris')
    sb.observe('hello there', False)
    data = json.loads(json.dumps(sb.to_json()))
    restored = StreamBuilder.from_json(data, now=clock)
    assert restored.to_json() == sb.to_json()
    assert restored.render(10_000) == sb.render(10_000)
    clock.advance(100)
    restored.observe('hello there you', True)
    assert user_events(restored)[-1]['text'] == 'you'


# --- prior actions survive trimming (the spec keeps them always) --------------------------

from app.stream import _render

MARK = {'action': 'mark', 'kind': 'date', 'span': 'word4', 'style': 'highlight'}
LOOKUP = {'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'word9'}}


def with_actions(n=30):
    sb = many_words(n)
    sb._prior = [PriorAction(after_index=1, action={'action': 'respond', 'text': 'hi'}),
                 PriorAction(after_index=5, action=MARK), PriorAction(after_index=5, action=LOOKUP),
                 PriorAction(after_index=n - 1, action={'action': 'skip', 'reason': 'done'})]
    return sb


def test_untrimmed_render_is_byte_equal_to_the_vendored_renderer():
    sb = with_actions()
    events = sb._events
    assert _render(events, sb._prior, 'v1') == render_stream(events, sb._prior)
    assert _render(events, []) == render_stream(events, [])
    assert _render([], sb._prior[:0]) == render_stream([], [])
    full, dropped = sb.render(10**9, version='v1')
    assert not dropped and full == render_stream(events, sb._prior)


def test_a_mark_after_a_dropped_event_is_kept_with_its_original_index():
    sb = with_actions()
    full, _ = sb.render(10**9, version='v1')
    text, dropped = sb.render(len(full) // 2, version='v1')
    assert dropped and len(text) <= len(full) // 2
    assert 'index=5 ' not in text
    line = '<assistant_action after=5>{"action": "mark", "kind": "date", "span": "word4", "style": "highlight"}</assistant_action>'
    assert text.count(line) == 1
    # It sits in the gap: after the last pinned event and before the first recent one.
    first_recent = min(i for i in range(PIN_FIRST_EVENTS, 30) if f'index={i} ' in text)
    pinned_end = text.index(f'index={PIN_FIRST_EVENTS - 1} ')
    assert pinned_end < text.index(line) < text.index(f'<stream_event index={first_recent} ')
    # Every prior action is still there, in its original order.
    order = [text.index(f'after={i}>') for i in (1, 5, 29)]
    assert order == sorted(order) and text.count('<assistant_action') == 4


def test_prior_actions_are_kept_when_every_event_is_dropped():
    sb = with_actions()
    full, _ = sb.render(10**9)
    smallest = next(b for b in range(len(full)) if _fits(sb, b))
    text, dropped = sb.render(smallest)
    assert dropped and '<stream_event' not in text
    assert text.count('<assistant_action') == 4
    assert text.index('<assistant_action after=29>') < text.index('<current_text>')


def test_marks_render_by_prompt_version_and_old_span_form_loads():
    sb, _ = builder()
    sb.observe('um so uh', True)
    sb.record_action({'action': 'mark', 'kind': 'filler', 'spans': ['um', 'uh'], 'style': 'highlight'})
    v2, _ = sb.render(10_000)
    assert v2.count('<assistant_action') == 1
    assert '{"action": "mark", "kind": "filler", "spans": ["um", "uh"], "style": "highlight"}' in v2
    v1, _ = sb.render(10_000, version='v1')
    assert v1.count('<assistant_action') == 2
    assert '{"action": "mark", "kind": "filler", "span": "um", "style": "highlight"}' in v1
    assert '{"action": "mark", "kind": "filler", "span": "uh", "style": "highlight"}' in v1
    data = sb.to_json()
    data['prior'] = [{'after_index': 0, 'action': {'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'}}]
    restored = StreamBuilder.from_json(data)
    assert restored.to_json()['prior'][0]['action']['spans'] == ['um']
    assert '"spans": ["um"]' in restored.render(10_000)[0]
