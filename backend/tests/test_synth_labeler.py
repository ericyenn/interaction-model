import sys

import pytest

from app.schema import system_prompt
from app.synth.labeler import TEACHER_RULES, make_labeler

STREAM = '<stream_event index=0 t+300ms source=user state=active revised=false>\nhi um\n</stream_event>\n<current_text>\nhi um\n</current_text>\n<PREDICT_THIS_ACTION>'


class FakeTeacher:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, max_tokens, cache_system=True, approved=False):
        self.calls.append({'system': system, 'user': user, 'cache_system': cache_system})
        return self.replies.pop(0)


def test_user_message_is_exactly_the_stream_and_system_is_prompt_plus_rules():
    t = FakeTeacher('{"action": "idle"}')
    assert make_labeler(t)(STREAM) == {'action': 'idle'}
    call = t.calls[0]
    assert call['user'] == STREAM
    assert call['system'] == system_prompt('v2') + '\n' + TEACHER_RULES
    assert call['cache_system'] is True


def test_json_wrapped_in_prose_is_parsed():
    t = FakeTeacher('Sure! {"action": "mark", "kind": "filler", "span": "um", "style": "highlight"} done.')
    assert make_labeler(t)(STREAM)['span'] == 'um'


def test_garbage_then_valid_succeeds_on_retry():
    t = FakeTeacher('no idea', '{"action": "idle"}')
    assert make_labeler(t)(STREAM) == {'action': 'idle'}
    assert len(t.calls) == 2


def test_garbage_twice_gives_invalid_sentinel():
    t = FakeTeacher('nope', 'still nope')
    out = make_labeler(t)(STREAM)
    assert out == {'action': 'invalid', 'raw': 'still nope'}
    assert len(t.calls) == 2


def test_rules_cover_required_points():
    for needle in ['um, umm, uh', '"you know"', 'hedge', 'filler', 'quotation', 'never mind',
                   'exact', 'already marked', 'nothing else']:
        assert needle.lower() in TEACHER_RULES.lower(), needle


def test_default_path_does_not_import_llm_or_anthropic():
    import subprocess
    code = ("import sys, app.synth.labeler, app.synth.batch_labeler, app.synth.checks;"
            "print('app.synth.llm' in sys.modules or 'anthropic' in sys.modules)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == 'False'


def test_rules_d3_followup_overlap_and_no_identical_string_rule():
    r = TEACHER_RULES
    assert 'lists EVERY currently visible unmarked target' in r
    assert 'in text order' in r
    assert 'nothing new has been typed since' in r and 'answer `idle`' in r
    assert 'never list overlapping spans' in r.lower() and '"March 3rd"' in r
    assert 'half-typed' in r
    assert 'identical string already marked' not in r.lower()
    assert 'Mark one target per action' not in r


def test_rules_json_examples_use_spans_not_span():
    assert '"spans": ["um", "uh"]' in TEACHER_RULES
    assert '"span":' not in TEACHER_RULES


def test_rules_keep_priority_order_and_inventory():
    r = TEACHER_RULES
    assert 'respond (the user addressed the assistant and is paused) > integrate or skip' in r
    assert '> delegate' in r and '> mark' in r and '> idle' in r
    assert 'um, umm, uh, uhh, er, erm, ah, hmm, hmmm, mm, "you know", "I mean"' in r
    assert 'date, name, amount, place, time, filler, hedge, word' in r


def test_rules_say_where_an_entry_lands_and_what_to_do_beyond_eight_targets():
    r = TEACHER_RULES
    assert 'earliest unmarked occurrence' in r and 'whole word' in r and 'inside a longer word' in r and 'longer exact span' in r
    assert 'more than 8 targets' in r and 'first eight in text order' in r and 'follow-up decision gets the rest' in r
    for word in ('scenario', 'selection', 'select'):
        assert word not in r.lower()
