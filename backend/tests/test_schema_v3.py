"""v3 prompt version: five actions, delegate ids, tool events without status. v2 must not change."""

import pytest

from app.model_schema import Event, PriorAction
from app.schema import (ACTIONS_V3, CANONICAL_FIELDS_V3, PROMPT_VERSIONS, actions_for, canonical_action,
                        format_action, parse_action, system_prompt)
from app.stream import _render


def test_prompt_versions_include_v3():
    assert PROMPT_VERSIONS[:3] == ('v1', 'v2', 'v3')  # v4 is added after v3


def test_actions_v3_order():
    assert ACTIONS_V3 == ('idle', 'mark', 'delegate', 'skip', 'respond')
    assert actions_for('v3') == ACTIONS_V3
    assert actions_for('v2') == ('idle', 'mark', 'delegate', 'integrate', 'skip', 'respond')
    with pytest.raises(ValueError):
        actions_for('v9')


def test_canonical_v3_shapes():
    assert CANONICAL_FIELDS_V3['delegate'] == ('action', 'task')
    d = canonical_action({'task': 'population of Lagos Nigeria', 'action': 'delegate', 'id': 'lookup_0'}, 'v3')
    assert list(d) == ['action', 'task']
    s = canonical_action({'reason': 'user answered', 'source': 'lookup_1', 'action': 'skip'}, 'v3')
    assert list(s) == ['action', 'source', 'reason']
    r = canonical_action({'text': 'yep, 1969', 'source': 'lookup_0', 'action': 'respond'}, 'v3')
    assert list(r) == ['action', 'source', 'text']
    m = canonical_action({'action': 'mark', 'style': 'highlight', 'span': 'um', 'kind': 'filler'}, 'v3')
    assert m == {'action': 'mark', 'kind': 'filler', 'spans': ['um'], 'style': 'highlight'}
    with pytest.raises(ValueError):
        canonical_action({'action': 'integrate', 'text': 'x', 'source': 'lookup_0'}, 'v3')
    with pytest.raises(ValueError):
        canonical_action({'action': 'respond'}, 'v3')


def test_canonical_v2_unchanged():
    assert canonical_action({'action': 'respond', 'text': 'hi'}) == {'action': 'respond', 'text': 'hi'}
    assert list(canonical_action({'reason': 'r', 'action': 'skip'})) == ['action', 'reason']


def test_parse_action_v3():
    assert parse_action('{"action": "respond", "source": "lookup_0", "text": "yep"}', 'v3') == {'action': 'respond', 'source': 'lookup_0', 'text': 'yep'}
    assert parse_action('{"action": "respond", "source": "lookup_0"}', 'v3') is None
    assert parse_action('{"action": "delegate", "task": "boiling point of ethanol"}', 'v3')['task']
    assert parse_action('{"action": "integrate", "text": "x", "source": "lookup_0"}', 'v3') is None
    assert parse_action('{"action": "skip", "reason": "no source"}', 'v3') is None
    assert parse_action('{"action": "mark", "kind": "filler", "spans": ["um"], "style": "highlight"}', 'v3')
    assert parse_action('{"action": "integrate", "text": "x", "source": "lookup_0"}') is not None  # v2 still parses it


def test_v3_prompt_lists_five_actions():
    p = system_prompt('v3')
    assert 'integrate' not in p
    for line in ('{"action": "idle"}', '"spans": [', '{"action": "delegate", "task":',
                 '{"action": "skip", "source":', '{"action": "respond", "source":'):
        assert line in p
    for phrase in ('hold', 'another person', 'quoted', 'rhetorical', 'contradicts', 'lookup_0',
                   'skip > respond > delegate > mark > idle'):
        assert phrase in p
    assert system_prompt('v2') != p


def _events():
    return [Event(index=0, t_ms=0, source='user', state='active', text='what year did abbey road come out?'),
            Event(index=1, t_ms=2000, source='tool', state='active', text='Abbey Road was released in 1969.',
                  tool_id='lookup_0', status='lookup_ready')]


def test_render_v3_tool_event_has_no_status():
    out = _render(_events(), [], 'v3')
    assert 'source=tool state=active revised=false tool_id=lookup_0>' in out
    assert 'status=' not in out


def test_render_v3_prior_delegate_shows_id():
    prior = [PriorAction(after_index=0, action={'action': 'delegate', 'task': 'Abbey Road release year', 'id': 'lookup_0'})]
    out = _render(_events(), prior, 'v3')
    assert '<assistant_action after=0>' + format_action(prior[0].action) + '</assistant_action>' in out
    assert '"id": "lookup_0"' in out


def test_render_v2_unchanged():
    out = _render(_events(), [], 'v2')
    assert 'tool_id=lookup_0 status=lookup_ready>' in out
