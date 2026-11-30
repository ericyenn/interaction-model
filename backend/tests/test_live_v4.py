"""v4 in the policy, action map and scoring list (plan 2026-11-26 Task 2)."""
import json
import math

import httpx
import pytest

from app import modal_transport as mt
from app.action_map import to_actions
from app.contracts import ACTIONS, Action, Snapshot
from app.tinker_policy import normalize_scores
from app.trained_policy import TrainedPolicy

BC = '{"action": "backchannel", "emotion": "surprise", "level": 3, "text": "wait he WHAT"}'


def test_scoring_list_is_v4():
    assert ACTIONS == ('idle', 'mark', 'delegate', 'skip', 'respond', 'backchannel')


class FakeTransport:
    def __init__(self, scores, completion):
        self.scores, self.completion, self.completed = scores, completion, []

    async def prepare(self):
        pass

    def prefix(self, stream_text):
        return [1]

    async def score_names(self, prefix):
        return [self.scores.get(a, math.log(1e-4)) for a in ACTIONS]

    async def complete(self, prefix, name):
        self.completed.append(name)
        return self.completion


async def test_v4_policy_selects_backchannel():
    t = FakeTransport({'backchannel': math.log(.8), 'idle': math.log(.1)}, BC)
    d = await TrainedPolicy(t, 'v4').decide(Snapshot(text='he ate the whole cake.'), 'STREAM')
    assert t.completed == ['backchannel']
    a = d.action
    assert (a.kind, a.emotion, a.level, a.text) == ('backchannel', 'surprise', 3, 'wait he WHAT')


async def test_v3_never_selects_backchannel():
    t = FakeTransport({'backchannel': math.log(.8), 'idle': math.log(.15)}, BC)
    d = await TrainedPolicy(t, 'v3').decide(Snapshot(text='x'), 'STREAM')
    assert d.selected_action == 'idle' and t.completed == []


def test_six_scores_required():
    with pytest.raises(ValueError, match='six'):
        normalize_scores([math.log(.5)] * 7)
    s = normalize_scores([math.log(.5)] + [math.log(.1)] * 5)
    assert set(s.probabilities) == set(ACTIONS)


def test_backchannel_action_contract():
    Action(kind='backchannel', emotion='joy', level=2, text='ha')
    for bad in ({'emotion': 'confusion', 'level': 2, 'text': 'ha'}, {'emotion': 'joy', 'level': 1, 'text': 'ha'}, {'emotion': 'joy', 'level': 4, 'text': 'ha'},
                {'emotion': 'joy', 'level': 2, 'text': ' '}):
        with pytest.raises(ValueError):
            Action(kind='backchannel', **bad)


def test_v4_map_backchannel():
    a, _ = to_actions(json.loads(BC), 'x', [], [], version='v4')
    assert (a[0].kind, a[0].emotion, a[0].level, a[0].text) == ('backchannel', 'surprise', 3, 'wait he WHAT')


async def test_modal_scores_six_names(monkeypatch):
    from tests.test_trained_policy import FakeRenderer, PieceTokenizer
    monkeypatch.setattr(PieceTokenizer, 'PIECES', ['idle', 'mark', 'delegate', 'skip', 'respond', 'backchannel'])
    for k, v in {'MODAL_URL': 'https://x', 'MODAL_KEY': 'k', 'MODAL_SECRET': 's'}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(mt, 'get_renderer', lambda m: FakeRenderer())
    bc_id = 1000 + PieceTokenizer.PIECES.index('backchannel')

    def server(request):
        if request.url.path == '/health':
            return httpx.Response(200)
        return httpx.Response(200, json={'output_ids': [], 'meta_info': {'finish_reason': {'type': 'stop'},
                                         'output_top_logprobs': [[[math.log(.7), bc_id, None]]]}})
    t = mt.ModalTransport(None, http_transport=httpx.MockTransport(server))
    t.prompt_version = 'v4'
    await t.prepare()
    scores = await t.score_names(t.prefix('hello'))
    assert len(scores) == 6 and scores[ACTIONS.index('backchannel')] == pytest.approx(math.log(.7))
