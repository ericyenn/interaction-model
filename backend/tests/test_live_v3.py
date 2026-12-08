"""v3 in the live policy and action map (plan 2026-11-25 Task 1)."""
import asyncio
import math

import pytest

from app.action_map import to_actions
from app.contracts import ACTIONS, Snapshot, Tool
from app.schema import APP_PROMPT_VERSIONS
from app.trained_policy import TrainedPolicy


def test_app_serves_v3():
    assert 'v3' in APP_PROMPT_VERSIONS


def test_v3_delegate_maps_task_to_query():
    a, _ = to_actions({'action': 'delegate', 'task': 'year abbey road came out'}, 'x', [], [], version='v3')
    assert a[0].kind == 'delegate' and a[0].query == 'year abbey road came out'


def test_v3_respond_and_skip_resolve_source():
    tools = [{'id': 't0', 'query': 'a', 'state': 'ready'}, {'id': 't1', 'query': 'b', 'state': 'pending'}]
    r, _ = to_actions({'action': 'respond', 'source': 'lookup_0', 'text': 'it was 1969'}, 'x', [], tools, version='v3')
    s, _ = to_actions({'action': 'skip', 'source': 'lookup_1', 'reason': 'no longer needed'}, 'x', [], tools, version='v3')
    assert (r[0].kind, r[0].lookup_id, r[0].text) == ('respond', 't0', 'it was 1969')
    assert (s[0].kind, s[0].lookup_id, s[0].reason) == ('skip', 't1', 'no longer needed')


def test_v3_unknown_source_raises():
    with pytest.raises(ValueError, match='unknown lookup'):
        to_actions({'action': 'skip', 'source': 'lookup_5', 'reason': 'r'}, 'x', [], [], version='v3')


def test_v2_mapping_unchanged():
    a, _ = to_actions({'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'q'}}, 'x', [], [])
    assert a[0].query == 'q'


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


async def test_v3_policy_ignores_integrate_score():
    t = FakeTransport({'integrate': math.log(.6), 'respond': math.log(.3)},
                      '{"action": "respond", "source": "lookup_0", "text": "it was 1969"}')
    snap = Snapshot(text='what year was abbey road', tools=[Tool(id='t0', query='abbey road year', state='ready')])
    d = await TrainedPolicy(t, 'v3').decide(snap, 'STREAM')
    assert t.completed == ['respond']
    assert d.selected_action == 'respond' and d.action.lookup_id == 't0' and d.action.text == 'it was 1969'


async def test_v3_respond_without_text_fails():
    t = FakeTransport({'respond': math.log(.9)}, '{"action": "respond", "source": "lookup_0"}')
    snap = Snapshot(text='x', tools=[Tool(id='t0', query='q', state='ready')])
    d = await TrainedPolicy(t, 'v3').decide(snap, 'STREAM')
    assert d.outcome == 'failed' and d.action is None


class ParallelTransport(FakeTransport):
    """Has generate(): one greedy sample of the whole action, run alongside the scoring call."""
    def __init__(self, scores, generated, completion=None):
        super().__init__(scores, completion)
        self.generated, self.order = generated, []

    async def score_names(self, prefix):
        self.order.append('score-start'); await asyncio.sleep(0); self.order.append('score-end')
        return await super().score_names(prefix)

    async def generate(self, prefix):
        self.order.append('gen-start'); await asyncio.sleep(0); self.order.append('gen-end')
        return self.generated


def ready_snapshot():
    return Snapshot(text='x', tools=[Tool(id='t0', query='q', state='ready')])


async def test_v3_scores_and_generates_in_parallel_and_skips_the_second_call():
    t = ParallelTransport({'respond': math.log(.9)}, '{"action": "respond", "source": "lookup_0", "text": "it was 1969"}')
    d = await TrainedPolicy(t, 'v3').decide(ready_snapshot(), 'STREAM')
    assert t.order[:2] == ['score-start', 'gen-start'] and t.completed == []
    assert d.action.kind == 'respond' and d.action.text == 'it was 1969'


async def test_v3_falls_back_to_prefilled_completion_when_the_sample_disagrees():
    t = ParallelTransport({'respond': math.log(.6), 'integrate': math.log(.3)},
                          '{"action": "integrate", "text": "x", "source": "lookup_0"}',
                          '{"action": "respond", "source": "lookup_0", "text": "it was 1969"}')
    d = await TrainedPolicy(t, 'v3').decide(ready_snapshot(), 'STREAM')
    assert t.completed == ['respond'] and d.action.text == 'it was 1969'


async def test_v3_respond_missing_source_uses_the_only_ready_lookup():
    t = ParallelTransport({'respond': math.log(.9)}, '{"action": "respond", "text": "it was 1969"}')
    d = await TrainedPolicy(t, 'v3').decide(ready_snapshot(), 'STREAM')
    assert d.action.kind == 'respond' and d.action.lookup_id == 't0'


class Continuing(FakeTransport):
    """Has complete_from(): a completion with the given head already written after the prefill."""
    def __init__(self, scores, completion, continued):
        super().__init__(scores, completion)
        self.continued, self.heads = continued, []

    async def complete_from(self, prefix, head):
        self.heads.append(head)
        return '{"action": "' + head + self.continued


async def test_respond_without_text_is_retried_with_text_prefilled():
    t = Continuing({'respond': math.log(.9)}, '{"action": "respond", "source": "lookup_0"}', 'april 15, 1947"}')
    d = await TrainedPolicy(t, 'v4').decide(ready_snapshot(), 'STREAM')
    assert t.heads == ['respond", "source": "lookup_0", "text": "']
    assert d.outcome != 'failed' and d.action.kind == 'respond'
    assert (d.action.lookup_id, d.action.text) == ('t0', 'april 15, 1947')


async def test_respond_retry_that_still_fails_is_a_failed_decision():
    t = Continuing({'respond': math.log(.9)}, '{"action": "respond", "source": "lookup_0"}', '')
    d = await TrainedPolicy(t, 'v4').decide(ready_snapshot(), 'STREAM')
    assert len(t.heads) == 1 and d.outcome == 'failed' and d.action is None


async def test_other_unparseable_actions_are_not_retried():
    t = Continuing({'skip': math.log(.9)}, '{"action": "skip", "source": "lookup_0"}', 'x"}')
    d = await TrainedPolicy(t, 'v4').decide(ready_snapshot(), 'STREAM')
    assert t.heads == [] and d.outcome == 'failed'
