import pytest

from app.action_map import _mark_actions, lookup_alias, resolve_lookup, to_action, to_actions
from app.schema import assign_occurrences


def mark(span, kind='filler'):
    return {'action': 'mark', 'kind': kind, 'span': span, 'style': 'highlight'}


TOOLS = [
    {'id': 'old', 'state': 'surfaced', 'sources': []},
    {'id': 'lookup_0', 'state': 'ready', 'sources': [{'id': 'src-a'}, {'id': 'src-b'}]},
    {'id': 'lookup_1', 'state': 'pending', 'sources': []},
    {'id': 'lookup_2', 'state': 'failed', 'sources': []},
]


def test_span_after_emoji_has_utf16_offsets():
    action = to_action(mark('um'), '😀 um ok', [], [])
    assert (action.kind, action.start, action.end, action.quote, action.category) == ('mark', 3, 5, 'um', 'filler')


def test_second_occurrence_is_marked_when_first_is_marked():
    action = to_action(mark('um'), 'um so um', [{'start': 0, 'end': 2, 'quote': 'um'}], [])
    assert (action.start, action.end) == (6, 8)


def test_span_marked_everywhere_raises():
    with pytest.raises(ValueError, match='already marked'):
        to_action(mark('um'), 'um ok', [{'start': 0, 'end': 2}], [])


def test_missing_span_raises():
    with pytest.raises(ValueError, match='does not occur'):
        to_action(mark('uh'), 'um ok', [], [])


@pytest.mark.parametrize('span', ['', 7])
def test_empty_or_non_text_span_raises(span):
    with pytest.raises(ValueError):
        to_action(mark(span), 'um ok', [], [])


def test_span_that_only_exists_in_the_space_joined_stream_raises():
    # The stream joins chunks with single spaces; the editor text has a newline.
    with pytest.raises(ValueError, match='does not occur'):
        to_action(mark('first line second'), 'first line\nsecond', [], [])


def test_integrate_requires_a_known_tool():
    with pytest.raises(ValueError, match='unknown tool'):
        to_action({'action': 'integrate', 'text': 'note', 'source': 'lookup_9'}, '', [], TOOLS)


def test_integrate_requires_a_tool_with_sources():
    with pytest.raises(ValueError, match='no sources'):
        to_action({'action': 'integrate', 'text': 'note', 'source': 'lookup_1'}, '', [], TOOLS)


def test_integrate_targets_a_card_with_the_first_source():
    action = to_action({'action': 'integrate', 'text': 'It opened in 1932.', 'source': 'lookup_0'}, '', [], TOOLS)
    assert (action.kind, action.destination, action.lookup_id, action.source_id, action.text) == (
        'integrate', 'card', 'lookup_0', 'src-a', 'It opened in 1932.')


def test_skip_uses_the_newest_pending_or_ready_tool():
    action = to_action({'action': 'skip', 'reason': 'user already knows'}, '', [], TOOLS)
    assert (action.kind, action.lookup_id, action.reason) == ('skip', 'lookup_1', 'user already knows')


def test_skip_without_an_open_tool_raises():
    with pytest.raises(ValueError, match='No pending or ready'):
        to_action({'action': 'skip', 'reason': 'x'}, '', [], [TOOLS[0], TOOLS[3]])


def test_delegate_respond_and_idle():
    delegate = to_action({'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'bridge opening year'}}, '', [], [])
    assert (delegate.kind, delegate.query) == ('delegate', 'bridge opening year')
    respond = to_action({'action': 'respond', 'text': 'Sure.'}, '', [], [])
    assert (respond.kind, respond.text) == ('respond', 'Sure.')
    assert to_action({'action': 'idle'}, '', [], []).kind == 'idle'


@pytest.mark.parametrize('kind', [None, '', 3])
def test_mark_kind_must_be_nonempty_text(kind):
    with pytest.raises(ValueError, match='kind'):
        to_action(mark('um', kind=kind), 'um ok', [], [])


@pytest.mark.parametrize('parsed', [
    {'action': 'respond', 'text': 'SECRETISH ' * 300},
    {'action': 'respond', 'text': '   '},
    {'action': 'integrate', 'text': 'SECRETISH ' * 300, 'source': 'lookup_0'},
])
def test_contract_violations_become_short_value_errors(parsed):
    with pytest.raises(ValueError) as info:
        to_action(parsed, '', [], TOOLS)
    assert type(info.value) is ValueError
    assert 'SECRETISH' not in str(info.value) and 'http' not in str(info.value)
    assert len(str(info.value)) < 100


@pytest.mark.parametrize('args', [None, 'q', {}, {'query': 3}])
def test_delegate_without_a_text_query_raises(args):
    with pytest.raises(ValueError):
        to_action({'action': 'delegate', 'tool': 'lookup', 'args': args}, '', [], [])


HEX_TOOLS = [
    {'id': 'a1b2', 'state': 'surfaced', 'sources': [{'id': 'src-old'}]},
    {'id': 'c3d4', 'state': 'ready', 'sources': [{'id': 'src-new'}]},
]


def test_lookup_alias_is_the_tool_index():
    assert lookup_alias(HEX_TOOLS, 'a1b2') == 'lookup_0'
    assert lookup_alias(HEX_TOOLS, 'c3d4') == 'lookup_1'


def test_resolve_lookup_prefers_raw_ids_then_aliases():
    assert resolve_lookup(HEX_TOOLS, 'c3d4')['id'] == 'c3d4'
    assert resolve_lookup(HEX_TOOLS, 'lookup_1')['id'] == 'c3d4'
    assert resolve_lookup(TOOLS, 'lookup_0')['id'] == 'lookup_0'  # a raw id wins over the alias
    assert resolve_lookup(HEX_TOOLS, 'lookup_2') is None
    assert resolve_lookup(HEX_TOOLS, 'lookup_x') is None


def test_integrate_echoing_a_training_style_alias_resolves_to_the_real_tool():
    action = to_action({'action': 'integrate', 'text': 'note', 'source': 'lookup_1'}, '', [], HEX_TOOLS)
    assert (action.lookup_id, action.source_id) == ('c3d4', 'src-new')


def test_relocate_mark_picks_the_nearest_free_occurrence_in_utf16_units():
    from app.action_map import relocate_mark
    text = '😀 um so um ok um'
    assert relocate_mark(text, 'um', 9, [], []) == (9, 11)
    assert relocate_mark(text, 'um', 9, [{'start': 9, 'end': 11}], []) == (3, 5)
    suppressed = [{'start': 3, 'quote': 'um'}]
    assert relocate_mark(text, 'um', 9, [{'start': 9, 'end': 11}], suppressed) == (15, 17)
    with pytest.raises(ValueError, match='no longer in the text'):
        relocate_mark('so ok', 'um', 3, [], [])
    with pytest.raises(ValueError, match='already marked or undone'):
        relocate_mark('um', 'um', 0, [{'start': 0, 'end': 2}], [])


# --- multi-span marks ------------------------------------------------------------

def marks(spans, kind='filler'):
    return {'action': 'mark', 'kind': kind, 'spans': spans, 'style': 'highlight'}


def test_two_spans_give_two_actions_with_utf16_ranges():
    actions, dropped = to_actions(marks(['um', 'uh']), '😀 um so uh', [], [])
    assert dropped == []
    assert [(a.kind, a.start, a.end, a.quote, a.category) for a in actions] == [
        ('mark', 3, 5, 'um', 'filler'), ('mark', 9, 11, 'uh', 'filler')]


def test_absent_span_is_dropped_with_a_reason():
    actions, dropped = to_actions(marks(['um', 'zzz']), 'um so uh', [], [])
    assert [a.quote for a in actions] == ['um']
    assert len(dropped) == 1 and 'does not occur' in dropped[0]


def test_repeated_string_takes_distinct_occurrences():
    actions, dropped = to_actions(marks(['um', 'um']), 'um so um', [], [])
    assert [(a.start, a.end) for a in actions] == [(0, 2), (6, 8)] and dropped == []


def test_repeated_string_with_one_occurrence_drops_the_second():
    actions, dropped = to_actions(marks(['um', 'um']), 'um so uh', [], [])
    assert [(a.start, a.end) for a in actions] == [(0, 2)]
    assert len(dropped) == 1 and 'already marked' in dropped[0]


def test_already_marked_occurrence_is_skipped():
    actions, dropped = to_actions(marks(['um', 'uh']), 'um so um uh', [{'start': 0, 'end': 2}], [])
    assert [(a.start, a.quote) for a in actions] == [(6, 'um'), (9, 'uh')] and dropped == []


def test_legacy_span_form_gives_one_action():
    actions, dropped = to_actions(mark('um'), 'um so uh', [], [])
    assert [(a.start, a.end) for a in actions] == [(0, 2)] and dropped == []


def test_nine_spans_raise():
    with pytest.raises(ValueError):
        to_actions(marks(['um'] * 9), 'um ' * 9, [], [])


def test_every_span_dropped_raises_the_first_reason():
    with pytest.raises(ValueError, match='does not occur'):
        to_actions(marks(['zzz', 'yyy']), 'um so uh', [], [])


def test_non_mark_actions_return_one_action():
    actions, dropped = to_actions({'action': 'respond', 'text': 'hi'}, 'x', [], [])
    assert [a.kind for a in actions] == ['respond'] and dropped == []


def test_overlapping_ranges_count_as_taken():
    text = 'We meet March 3rd.'
    parsed = {'action': 'mark', 'kind': 'date', 'spans': ['March', 'March 3rd'], 'style': 'highlight'}
    actions, dropped = to_actions(parsed, text, [], [])
    assert [a.quote for a in actions] == ['March']
    assert dropped == ['Mark span is already marked']
    # An existing mark that merely overlaps also blocks the span.
    existing = [{'start': 3, 'end': 8, 'quote': 'meet ', 'category': 'x'}]
    with pytest.raises(ValueError):
        to_actions({'action': 'mark', 'kind': 'date', 'spans': ['et March'], 'style': 'highlight'}, text, existing, [])


# --- drift guard: the app's span placement and the generator-side checker must agree -----------

def _u16(text, i):
    return len(text[:i].encode('utf-16-le')) // 2


def _py_index(text, u16):
    return next(i for i in range(len(text) + 1) if _u16(text, i) == u16)


@pytest.mark.parametrize('text,taken,spans', [
    ('😀 um ok 😀 um so um', [], ['um', 'um']),  # non-BMP text before every span
    ('😀 um ok 😀 um so um', [(2, 4)], ['um', 'um']),  # a prior mark takes the first occurrence
    ('um so um so um', [], ['um', 'um', 'um']),
    ('um so um', [], ['um', 'um', 'um']),  # more entries than occurrences
    ('March 3rd and March', [], ['March 3rd', 'March']),  # the second entry lands on the later occurrence
    ('March 3rd and March', [], ['March', 'March 3rd']),  # overlap with an earlier entry counts as taken
    ('abcd abcd', [(0, 2)], ['cd', 'bc']),  # overlapping a prior mark counts as taken
    ('abcd', [(0, 2)], ['cd']),  # merely touching a prior mark is free
    ('ab ab ab', [(0, 2), (3, 5)], ['ab']),  # first two taken, the third is free
    ('ab ab', [(0, 2), (3, 5)], ['ab']),  # nothing free
    ('日本 😀😀 日本 x', [(0, 2)], ['日本', '😀😀', 'x']),
    ('a 😀 b 😀 c', [], ['😀', '😀', '😀']),
    ("underline 'later': later later", [], ['later', 'later']),
    ('adjust just justice just', [], ['just', 'just']),
])
def test_mark_actions_agree_with_assign_occurrences(text, taken, spans):
    want = [r for r in assign_occurrences(text, taken, spans) if r is not None]
    marks = [{'start': _u16(text, a), 'end': _u16(text, b)} for a, b in taken]
    parsed = {'action': 'mark', 'kind': 'word', 'spans': spans, 'style': 'highlight'}
    if not want:
        with pytest.raises(ValueError):
            _mark_actions(parsed, text, marks)
        return
    actions, dropped = _mark_actions(parsed, text, marks)
    got = [(_py_index(text, a.start), _py_index(text, a.end)) for a in actions]
    assert got == want
    assert len(dropped) == len(spans) - len(want)


# --- final review I5: spans already marked at exactly that range ---------------------------

def test_a_span_marked_exactly_there_with_no_free_occurrence_is_returned_as_already_marked():
    existing = [{'start': 0, 'end': 2, 'quote': 'um'}]
    actions, dropped = to_actions(marks(['um', 'uh']), 'um so uh', existing, [])
    assert [(a.start, a.end, a.quote) for a in actions] == [(0, 2, 'um'), (6, 8, 'uh')] and dropped == []
    only, dropped = to_actions(marks(['um']), 'um ok', existing, [])  # no longer a failure
    assert [(a.start, a.end) for a in only] == [(0, 2)] and dropped == []


def test_a_free_occurrence_still_wins_and_each_existing_mark_is_claimed_once():
    existing = [{'start': 0, 'end': 2}]
    actions, dropped = to_actions(marks(['um', 'um', 'um']), 'um so um', existing, [])
    assert [(a.start, a.end) for a in actions] == [(6, 8), (0, 2)]
    assert dropped == ['Mark span is already marked']


def test_an_overlapping_or_differently_ranged_mark_still_drops_the_span():
    with pytest.raises(ValueError, match='already marked'):
        to_actions(marks(['um']), 'um so', [{'start': 0, 'end': 5}], [])


def test_relocated_mark_skips_quoted_mentions_and_partial_words():
    from app.action_map import relocate_mark

    text = "😀 'just' adjust just"
    start = _u16(text, text.rindex('just'))
    assert relocate_mark(text, 'just', 0, [], []) == (start, start + 4)
    with pytest.raises(ValueError):
        relocate_mark("'just' adjust", 'just', 0, [], [])
