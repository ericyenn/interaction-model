import json

import pytest

from app.contracts import ACTIONS
from app.model_schema import render_stream
from app.probe_trained import FIXTURES, action_token_sequences, first_token_labels, stream_from_rendered


def test_every_fixture_stream_re_renders_byte_for_byte():
    for line in FIXTURES.read_text().splitlines():
        content = json.loads(line)['messages'][1]['content']
        events, prior = stream_from_rendered(content)
        assert render_stream(events, prior) == content


def test_tool_events_and_prior_actions_are_recovered():
    row = next(json.loads(l) for l in FIXTURES.read_text().splitlines() if 'lookup_ready' in l)
    events, prior = stream_from_rendered(row['messages'][1]['content'])
    assert events[-1].source == 'tool' and events[-1].tool_id == 'lookup_0'
    assert prior[0].after_index == 7 and prior[0].action['action'] == 'delegate'


def test_shared_first_token_is_rejected():
    sequences = {name: [i + 1, 99] for i, name in enumerate(ACTIONS)}
    assert first_token_labels(sequences) == [1, 2, 3, 4, 5, 6]
    sequences['skip'] = [sequences['idle'][0], 7]
    with pytest.raises(ValueError, match='share a first token'):
        first_token_labels(sequences)


class CharTokenizer:
    """One token per character, except that `merge` is a single token."""

    def __init__(self, merge=None):
        self.merge = merge

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if self.merge and text.startswith(self.merge, i):
                out.append(-1)
                i += len(self.merge)
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, ids):
        return ''.join(self.merge if t == -1 else chr(t) for t in ids)


def test_action_sequences_are_taken_at_the_prefix_boundary():
    tok = CharTokenizer()
    prefix = tok.encode('{"action": "')
    sequences = action_token_sequences(tok, prefix)
    assert sequences['idle'] == [ord(c) for c in 'idle']


def test_name_that_retokenizes_the_prefix_is_rejected():
    tok = CharTokenizer(merge='"idle')
    with pytest.raises(ValueError, match='changes the prefix tokenization'):
        action_token_sequences(tok, tok.encode('{"action": "'))
