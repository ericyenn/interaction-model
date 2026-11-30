"""Prompt version v4: v3 plus the backchannel action (plan 2026-11-26 Task 1)."""
import hashlib
import json

import pytest

from app import schema
from app.schema import (ACTIONS_V3, ACTIONS_V4, EMOTIONS, MAX_BACKCHANNEL_WORDS, SYSTEM_PROMPT_V3, SYSTEM_PROMPT_V4,
                        actions_for, canonical_action, parse_action, uses_v3_stream)
from app.stream import StreamBuilder

BC = {"action": "backchannel", "emotion": "surprise", "level": 3, "text": "wait he WHAT"}


def test_v4_actions():
    assert ACTIONS_V4 == ACTIONS_V3 + ('backchannel',)
    assert actions_for('v4') == ACTIONS_V4
    assert EMOTIONS == ('joy', 'sadness', 'anger', 'disgust', 'fear', 'surprise') and MAX_BACKCHANNEL_WORDS == 10
    assert 'v4' in schema.PROMPT_VERSIONS and 'v4' in schema.APP_PROMPT_VERSIONS
    assert uses_v3_stream('v3') and uses_v3_stream('v4') and not uses_v3_stream('v2')


def test_v4_parse_valid():
    assert parse_action(json.dumps(BC), 'v4') == BC
    assert parse_action('{"action": "delegate", "task": "find x"}', 'v4') == {'action': 'delegate', 'task': 'find x'}


@pytest.mark.parametrize('change', [
    {'level': '2'}, {'level': True}, {'level': 0}, {'level': 4}, {'level': 2.0},
    {'emotion': 'confusion'}, {'text': ''}, {'text': '   '}, {'text': 'one two three four five six seven eight nine ten eleven'},
])
def test_v4_parse_rejects(change):
    assert parse_action(json.dumps({**BC, **change}), 'v4') is None


def test_v4_parse_rejects_missing_field_and_v3_rejects_backchannel():
    assert parse_action(json.dumps({k: v for k, v in BC.items() if k != 'level'}), 'v4') is None
    assert parse_action(json.dumps(BC), 'v3') is None


def test_v4_level_one_is_invalid():
    """Level 1 moments get no reaction (idle): only levels 2 and 3 exist."""
    assert parse_action(json.dumps({**json.loads(json.dumps(BC)), 'level': 1}), 'v4') is None
    assert parse_action(json.dumps({**json.loads(json.dumps(BC)), 'level': 2}), 'v4') is not None


def test_v4_canonical_order():
    shuffled = {'text': 'ha', 'level': 2, 'action': 'backchannel', 'emotion': 'joy'}
    assert list(canonical_action(shuffled, 'v4')) == ['action', 'emotion', 'level', 'text']


def test_v4_prompt_contains_rule_and_priority():
    assert '{"action": "backchannel", "emotion": <joy|sadness|anger|disgust|fear|surprise>, "level": <2|3>, "text": <short reaction>}' in SYSTEM_PROMPT_V4
    assert '- Backchannel to react like a friend reading over the user\'s shoulder' in SYSTEM_PROMPT_V4
    assert 'skip > respond > delegate > backchannel > mark > idle.' in SYSTEM_PROMPT_V4
    assert 'skip > respond > delegate > mark > idle.' not in SYSTEM_PROMPT_V4
    assert SYSTEM_PROMPT_V4.index('"action": "respond"') < SYSTEM_PROMPT_V4.index('"action": "backchannel"')
    assert schema.system_prompt('v4') == SYSTEM_PROMPT_V4


def test_v3_prompt_unchanged():
    assert hashlib.sha256(SYSTEM_PROMPT_V3.encode()).hexdigest() == 'b55bec2e5c6ea5eb5fd2436f5faec7f23b1b0d2a6d8555025f67c705716989e7'


def test_v4_stream_prior_backchannel_keeps_text_respond_does_not():
    sb = StreamBuilder(now=lambda: 0.0)
    sb.observe('my dog ate the cake. ', typing=False, at=0.0)
    sb.record_action(dict(BC))
    sb.record_action({'action': 'respond', 'source': 'lookup_0', 'text': 'secret reply'})
    text, _ = sb.render(10**6, version='v4')
    assert '{"action": "backchannel", "emotion": "surprise", "level": 3, "text": "wait he WHAT"}' in text
    assert '{"action": "respond", "source": "lookup_0"}' in text and 'secret reply' not in text
