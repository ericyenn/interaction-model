import copy

import pytest

from app import model_schema, schema
from app.schema import (MAX_SPANS, PROMPT_VERSIONS, SYSTEM_PROMPT_V2, build_messages, mark_spans,
                        normalize_mark, parse_action, render_prior_mark, system_prompt)
import json


def j(obj):
    return json.dumps(obj)


LEGACY = {'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'}
MULTI = {'action': 'mark', 'kind': 'filler', 'spans': ['um', 'uh'], 'style': 'highlight'}


def test_parse_accepts_legacy_and_spans_forms():
    assert parse_action(j(LEGACY)) == LEGACY
    assert parse_action(j(MULTI)) == MULTI


@pytest.mark.parametrize('spans', [[], ['a'] * (MAX_SPANS + 1), ['um', 3], ['um', ''], 'um'])
def test_parse_rejects_bad_span_lists(spans):
    assert parse_action(j({**MULTI, 'spans': spans})) is None


def test_parse_accepts_exactly_max_spans():
    assert MAX_SPANS == 8
    assert parse_action(j({**MULTI, 'spans': ['a'] * 8})) is not None


def test_parse_rejects_missing_span_and_spans_and_other_mark_keys():
    assert parse_action(j({'action': 'mark', 'kind': 'f', 'style': 'highlight'})) is None
    assert parse_action(j({'action': 'mark', 'spans': ['um'], 'style': 'highlight'})) is None
    assert parse_action(j({'action': 'mark', 'kind': 'f', 'spans': ['um']})) is None
    assert parse_action(j({'action': 'mark', 'kind': 'f', 'span': '', 'style': 'highlight'})) is None


def test_parse_other_actions_match_vendored():
    for text in ['{"action": "idle"}', '{"action": "respond", "text": "hi"}', '{"action": "respond"}',
                 '{"action": "nope"}', 'garbage', 'x {"action": "skip", "reason": "r"} y',
                 '{"action": "delegate", "tool": "lookup", "args": {"query": "q"}}']:
        assert parse_action(text) == model_schema.parse_action(text)


def test_mark_spans_both_forms_and_invalid():
    assert mark_spans(LEGACY) == ['um']
    assert mark_spans(MULTI) == ['um', 'uh']
    assert mark_spans({'action': 'idle'}) == []
    assert mark_spans({**MULTI, 'spans': []}) == []
    assert mark_spans({**MULTI, 'spans': ['a', 1]}) == []
    assert mark_spans({'action': 'mark', 'kind': 'f', 'style': 'highlight'}) == []


def test_normalize_mark_gives_spans_form_without_mutating():
    before = copy.deepcopy(LEGACY)
    out = normalize_mark(LEGACY)
    assert LEGACY == before
    assert out == {'action': 'mark', 'kind': 'filler', 'spans': ['um'], 'style': 'highlight'}
    assert 'span' not in out
    assert normalize_mark(MULTI) == MULTI
    assert normalize_mark(MULTI) is not MULTI


def test_render_prior_mark_v2_one_line_v1_one_per_span():
    assert render_prior_mark(MULTI, 'v2') == [model_schema.format_action(MULTI)]
    assert render_prior_mark(LEGACY, 'v2') == [model_schema.format_action(normalize_mark(LEGACY))]
    lines = render_prior_mark(MULTI, 'v1')
    assert lines == [model_schema.format_action({'action': 'mark', 'kind': 'filler', 'span': s, 'style': 'highlight'})
                     for s in ('um', 'uh')]
    assert render_prior_mark(LEGACY, 'v1') == [model_schema.format_action(LEGACY)]


def test_system_prompt_versions():
    assert PROMPT_VERSIONS[:3] == ('v1', 'v2', 'v3')  # v4 is added after v3
    assert system_prompt('v1') == model_schema.SYSTEM_PROMPT
    v2 = system_prompt('v2')
    assert v2 == SYSTEM_PROMPT_V2 != system_prompt('v1')
    assert 'spans' in v2
    assert 'in one action, listing the spans in text order' in v2
    assert 'Never mark the same span twice' not in v2
    with pytest.raises(ValueError):
        system_prompt('v9')


def test_v2_prompt_keeps_every_other_rule_word_for_word():
    v1_lines = model_schema.SYSTEM_PROMPT.splitlines()
    v2_lines = SYSTEM_PROMPT_V2.splitlines()
    assert len(v1_lines) == len(v2_lines)
    changed = [(a, b) for a, b in zip(v1_lines, v2_lines) if a != b]
    assert len(changed) == 2  # the mark line and the mark rule


def test_build_messages_versions():
    assert build_messages('p', 'v1')[0]['content'] == model_schema.SYSTEM_PROMPT
    assert build_messages('p')[0]['content'] == SYSTEM_PROMPT_V2
    assert build_messages('p', 'v2')[1] == {'role': 'user', 'content': 'p'}
    with pytest.raises(ValueError):
        build_messages('p', 'v9')


def test_reexports_are_the_vendored_objects():
    for name in ('Event', 'PriorAction', 'ACTIONS', 'PREDICT_MARKER', 'current_text', 'render_event',
                 'render_stream', 'format_action'):
        assert getattr(schema, name) is getattr(model_schema, name)
    assert schema.REQUIRED_KEYS['mark'] == ('kind', 'style')
    assert schema.REQUIRED_KEYS['respond'] == model_schema.REQUIRED_KEYS['respond']


CONTROLLER_SHAPED = {'action': 'mark', 'kind': 'filler', 'style': 'highlight', 'span': 'um'}
V2_BYTES = '{"action": "mark", "kind": "filler", "spans": ["um"], "style": "highlight"}'
V1_BYTES = '{"action": "mark", "kind": "filler", "span": "um", "style": "highlight"}'


def test_canonical_key_order_is_independent_of_input_order():
    prompt_shaped = {'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'}
    spans_shaped = {'style': 'highlight', 'spans': ['um'], 'kind': 'filler', 'action': 'mark'}
    for action in (CONTROLLER_SHAPED, prompt_shaped, spans_shaped):
        assert render_prior_mark(action, 'v2') == [V2_BYTES]
        assert render_prior_mark(action, 'v1') == [V1_BYTES]
        assert list(normalize_mark(action)) == ['action', 'kind', 'spans', 'style']
    assert render_prior_mark(prompt_shaped, 'v1') == [
        schema.format_action({'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'})]


def test_extra_keys_follow_the_canonical_ones():
    action = {'zzz': 1, 'style': 'highlight', 'span': 'um', 'kind': 'f', 'action': 'mark'}
    assert list(normalize_mark(action)) == ['action', 'kind', 'spans', 'style', 'zzz']
    assert json.loads(render_prior_mark(action, 'v1')[0]).keys() == {'action', 'kind', 'span', 'style', 'zzz'}
    assert list(json.loads(render_prior_mark(action, 'v1')[0])) == ['action', 'kind', 'span', 'style', 'zzz']


def test_both_span_and_spans_is_rejected():
    assert parse_action(j({**MULTI, 'span': 'um'})) is None


def test_parser_edge_cases_in_span_text():
    for text in ['a {b} c', 'say "hi"', 'back\\slash', 'x } y { z']:
        action = {'action': 'mark', 'kind': 'k', 'spans': [text], 'style': 'highlight'}
        assert parse_action(j(action)) == action
        legacy = {'action': 'mark', 'kind': 'k', 'span': text, 'style': 'highlight'}
        assert parse_action(j(legacy)) == legacy


def test_duplicate_spans_are_accepted():
    action = {**MULTI, 'spans': ['um', 'um']}
    assert parse_action(j(action)) == action
    assert mark_spans(action) == ['um', 'um']


def test_mark_with_neither_key_is_rejected():
    assert parse_action(j({'action': 'mark', 'kind': 'f', 'style': 'highlight'})) is None


# ---------- assign_occurrences ----------

def test_assign_occurrences_takes_next_untaken_occurrence_in_order():
    from app.schema import assign_occurrences
    assert assign_occurrences('um so um', [], ['um', 'um']) == [(0, 2), (6, 8)]
    assert assign_occurrences('um so um', [], ['um', 'um', 'um']) == [(0, 2), (6, 8), None]
    assert assign_occurrences('um so um', [(0, 2)], ['um']) == [(6, 8)]
    assert assign_occurrences('um so', [], ['banana']) == [None]


def test_assign_occurrences_overlap_is_taken_but_touching_is_not():
    from app.schema import assign_occurrences
    assert assign_occurrences('March 3rd', [], ['March 3rd', 'March']) == [(0, 9), None]
    assert assign_occurrences('March 3rd', [], ['March', 'March 3rd']) == [(0, 5), None]
    assert assign_occurrences('$5$6', [(0, 2)], ['$6']) == [(2, 4)]  # adjacent, not overlapping
    assert assign_occurrences('xx xx', [(0, 2)], ['xx']) == [(3, 5)]


def test_assign_occurrences_does_not_mutate_taken_and_can_be_empty():
    from app.schema import assign_occurrences
    taken = [(0, 2)]
    assign_occurrences('um um', taken, ['um'])
    assert taken == [(0, 2)]
    assert assign_occurrences('um', [], []) == []


# --- canonical_action (final review I1) ---------------------------------------------

CANONICAL = [
    {'action': 'idle'},
    {'action': 'mark', 'kind': 'filler', 'spans': ['um', 'uh'], 'style': 'highlight'},
    {'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'capital of Egypt'}},
    {'action': 'integrate', 'text': 'Cairo.', 'source': 'lookup_0'},
    {'action': 'skip', 'reason': 'not needed'},
    {'action': 'respond', 'text': 'Hello.'},
]


@pytest.mark.parametrize('action', CANONICAL)
def test_canonical_action_returns_a_canonical_label_byte_identical(action):
    from app.schema import canonical_action, format_action
    out = canonical_action(copy.deepcopy(action))
    assert out == action and format_action(out) == format_action(action) and list(out) == list(action)


@pytest.mark.parametrize('action', CANONICAL)
def test_canonical_action_reorders_scrambled_keys_and_drops_extra_keys(action):
    from app.schema import canonical_action, format_action
    scrambled = dict(reversed(list({**action, 'note': 'x', 'source' if action['action'] != 'integrate' else 'extra': 'y'}.items())))
    out = canonical_action(scrambled)
    assert format_action(out) == format_action(action)
    assert format_action(out).startswith('{"action": "')


def test_canonical_action_mark_from_legacy_span_and_errors():
    from app.schema import canonical_action
    assert canonical_action({'style': 'highlight', 'span': 'um', 'kind': 'filler', 'action': 'mark'}) == {
        'action': 'mark', 'kind': 'filler', 'spans': ['um'], 'style': 'highlight'}
    for bad in ({'action': 'dance'}, {'action': 'invalid', 'raw': 'x'}, {}, 'idle',
                {'action': 'skip'}, {'action': 'mark', 'kind': 'f', 'style': 'highlight'},
                {'action': 'mark', 'kind': 'f', 'span': 'a', 'spans': ['a'], 'style': 'highlight'}):
        with pytest.raises(ValueError):
            canonical_action(bad)
