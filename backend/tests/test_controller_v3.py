"""Controller v3 path (plan 2026-11-25 Task 3): delegate ids, parallel lookups, skip/respond by source,
answer-only tool events, failed lookups ignored, no auto-skip, follow-ups as in training."""
import asyncio

from app.contracts import Action, Decision, Source
from app.controller import Controller
from app.store import Store

HOBBIT = 'The Hobbit was first published in 1937.'


class QueuePolicy:
    """Trained-style fake: each decision takes the next step; a step is an Action or f(snapshot) -> Action."""
    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    async def decide(self, s, stream_text):
        self.seen.append(stream_text)
        step = self.steps.pop(0) if self.steps else Action(kind='idle')
        a = step(s) if callable(step) else step
        return Decision(snapshot=s, selected_action=a.kind, action=a, provenance='tinker')


class ControlledAgent:
    """search(tool) waits until the test resolves that query."""
    def __init__(self):
        self.futures = {}

    def _future(self, q):
        return self.futures.setdefault(q, asyncio.get_event_loop().create_future())

    async def search(self, tool):
        return await self._future(tool.query)

    def answer(self, q, text):
        self._future(q).set_result(None if text is None else text)


class Agent(ControlledAgent):
    async def search(self, tool):
        text = await self._future(tool.query)
        if text is None:
            return tool.model_copy(update=dict(state='failed', provenance='model', reason='not found'))
        return tool.model_copy(update=dict(state='ready', provenance='model', answer=text))


def make(tmp_path, policy, version='v3'):
    return Controller(Store(tmp_path / 's.sqlite'), source='tinker', policy=policy, search=Agent(), prompt_version=version)


async def settle(c):
    """Let resolved lookups land and any decision loop finish (pending lookups stay pending)."""
    for _ in range(30):
        await asyncio.sleep(0)
        if c.worker and not c.worker.done():
            await asyncio.wait_for(asyncio.shield(c.worker), 5)


def tool_of(c, i):
    return c.state['snapshot']['tools'][i]


def rendered(c):
    return c.stream.render(10**9, version='v3')[0]


def delegate(task):
    return Action(kind='delegate', query=task)


def respond(i, text):
    return lambda s: Action(kind='respond', lookup_id=s.tools[i].id, text=text)


def skip(i, reason='no longer needed'):
    return lambda s: Action(kind='skip', lookup_id=s.tools[i].id, reason=reason)


async def test_two_delegates_out_of_order(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), delegate('moon distance'), respond(0, 'it came out in 1937')))
    await c.input(text='hobbit year and moon distance please', revision=1, typing=False)
    await c.step(); await c.step()
    assert [t['state'] for t in c.state['snapshot']['tools']] == ['pending', 'pending']
    c.search.answer('moon distance', 'The Moon is about 384,400 km away.'); await settle(c)
    c.search.answer('year hobbit', HOBBIT); await settle(c)
    text = rendered(c)
    assert text.index('tool_id=lookup_1>\nThe Moon') < text.index(f'tool_id=lookup_0>\n{HOBBIT}')
    await c.step()
    assert (c.state['cards'][0]['text'], c.state['cards'][0]['query']) == ('it came out in 1937', 'year hobbit')
    # the other ready answer is said with it (one bubble), so both are surfaced
    assert tool_of(c, 0)['state'] == 'surfaced' and tool_of(c, 1)['state'] == 'surfaced'
    assert '{"action": "respond", "source": "lookup_0"}' in rendered(c)


async def test_stream_tool_event_is_answer_only(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); c.search.answer('year hobbit', HOBBIT); await settle(c)
    text = rendered(c)
    assert f'tool_id=lookup_0>\n{HOBBIT}\n</stream_event>' in text and 'status=' not in text


async def test_delegate_prior_line_has_id(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step()
    assert '{"action": "delegate", "task": "year hobbit", "id": "lookup_0"}' in rendered(c)


async def test_same_task_twice_is_blocked_and_three_pending_cap(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('a'), delegate(' A '), delegate('b'), delegate('c'), delegate('d')))
    await c.input(text='several questions here', revision=1, typing=False)
    for _ in range(5):
        await c.step()
    assert [t['query'] for t in c.state['snapshot']['tools']] == ['a', 'b', 'c']
    assert [d['outcome'] for d in c.state['decisions']] == ['executed', 'blocked', 'executed', 'executed', 'blocked']


async def test_skip_pending_drops_result(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), skip(0)))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); await c.step()
    c.search.answer('year hobbit', HOBBIT); await settle(c)
    assert tool_of(c, 0)['state'] == 'skipped' and HOBBIT not in rendered(c)
    assert '{"action": "skip", "source": "lookup_0", "reason": "no longer needed"}' in rendered(c)


async def test_skip_of_closed_lookup_is_blocked(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), skip(0), skip(0)))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); await c.step(); await c.step()
    assert c.state['decisions'][-1]['outcome'] == 'blocked' and c.state['decisions'][-1]['reason'] == 'Lookup is not open'


async def test_not_found_ignored(tmp_path):
    policy = QueuePolicy(delegate('my cousin birthday'))
    c = make(tmp_path, policy)
    await c.set_mode('live')
    await c.input(text='when is my cousin birthday', revision=1, typing=False); await settle(c)
    calls = len(policy.seen)
    c.search.answer('my cousin birthday', None); await settle(c)
    assert tool_of(c, 0)['state'] == 'failed' and 'source=tool' not in rendered(c)
    assert len(policy.seen) == calls  # no decision on a failed lookup


async def test_respond_while_typing_executes(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('magna carta'), respond(0, 'quick check: it was King John, not Edward')))
    await c.input(text='the magna carta was signed by edward', revision=1, typing=False)
    await c.step(); c.search.answer('magna carta', 'King John sealed the Magna Carta in 1215.'); await settle(c)
    await c.input(text='the magna carta was signed by edward in', revision=2, typing=True)
    await c.step()
    assert c.state['decisions'][-1]['outcome'] == 'executed' and c.state['cards'][-1]['text'].startswith('quick check')


async def test_respond_needs_ready(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), respond(0, 'it came out in 1937')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); await c.step()
    d = c.state['decisions'][-1]
    assert (d['outcome'], d['reason']) == ('blocked', 'Lookup has no ready result') and not c.state['cards']


async def test_empty_respond_is_blocked(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), respond(0, '  ')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); c.search.answer('year hobbit', HOBBIT); await settle(c); await c.step()
    assert c.state['decisions'][-1]['outcome'] in ('blocked', 'failed') and not c.state['cards']  # the Action contract may reject it first


async def test_no_autoskip_v3_while_the_request_is_still_there(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step()
    await c.input(text='when was the hobit published? never mind, the date is in the back of the book', revision=2,
                  typing=False)  # a typo and more text: the request is still there, so the model decides
    assert tool_of(c, 0)['state'] == 'pending'


async def test_a_lookup_closes_when_its_request_text_is_deleted(tmp_path):
    policy = QueuePolicy(delegate('year hobbit'), delegate('moon distance'), respond(1, 'about 384,400 km'))
    c = make(tmp_path, policy, version='v4')
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step()
    c.search.answer('year hobbit', HOBBIT); await settle(c)
    assert tool_of(c, 0)['state'] == 'ready'
    await c.input(text='', revision=2, typing=False)  # the user clears the box (or deletes that passage)
    assert tool_of(c, 0)['state'] == 'skipped'
    await c.input(text='how far away is the moon', revision=3, typing=False)
    await c.step()
    c.search.answer('moon distance', 'The Moon is about 384,400 km away.'); await settle(c)
    await c.step()
    assert [k['text'] for k in c.state['cards']] == ['about 384,400 km']  # the old answer is not said with it


async def test_autoskip_still_in_v2(tmp_path):
    c = make(tmp_path, QueuePolicy(Action(kind='delegate', query='year hobbit')), version='v2')
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step()
    await c.input(text='never mind', revision=2, typing=False)
    assert tool_of(c, 0)['state'] == 'skipped'


async def test_followup_after_respond_when_other_open(tmp_path):
    policy = QueuePolicy(delegate('year hobbit'), delegate('moon distance'), respond(0, 'it came out in 1937'))
    c = make(tmp_path, policy)
    await c.set_mode('live'); await settle(c)
    await c.input(text='when was the hobbit published', revision=1, typing=False); await settle(c)
    await c.input(text='when was the hobbit published and how far is the moon', revision=2, typing=False); await settle(c)
    n = len(policy.seen)
    c.search.answer('year hobbit', HOBBIT); await settle(c)
    assert len(policy.seen) == n + 2  # the tool result, then one follow-up after the respond (moon still open)
    assert policy.seen[-1].count('"action": "respond"') == 1


async def test_restart_fails_pending_without_stream_event(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit')))
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); await c.close()
    r = Controller(c.store, source='tinker', policy=QueuePolicy(), search=Agent(), state=c.state, prompt_version='v3')
    assert tool_of(r, 0)['state'] == 'failed' and 'source=tool' not in rendered(r)


async def test_ready_lookup_without_answer_uses_first_excerpt_or_is_ignored(tmp_path):
    class SourcesOnly(Agent):
        async def search(self, tool):
            await self._future(tool.query)
            if tool.query == 'empty':
                return tool.model_copy(update=dict(state='ready'))
            src = Source(id='s', title='NASA', url='https://example.test', excerpt='Apollo 11 landed in 1969.')
            return tool.model_copy(update=dict(state='ready', sources=[src]))
    c = Controller(Store(tmp_path / 's.sqlite'), source='tinker', policy=QueuePolicy(delegate('apollo'), delegate('empty')),
                   search=SourcesOnly(), prompt_version='v3')
    await c.input(text='when did apollo 11 land', revision=1, typing=False)
    await c.step(); await c.step()
    c.search.answer('apollo', ''); c.search.answer('empty', ''); await settle(c)
    assert 'tool_id=lookup_0>\nApollo 11 landed in 1969.' in rendered(c) and 'tool_id=lookup_1' not in rendered(c)
    assert tool_of(c, 1)['state'] == 'failed'


class SlowPolicy(QueuePolicy):
    """Each decision waits until the test releases it, so the text can change mid-decision."""
    def __init__(self, *steps):
        super().__init__(*steps)
        self.started, self.release = asyncio.Event(), asyncio.Event()

    async def decide(self, s, stream_text):
        self.started.set()
        await self.release.wait()
        return await super().decide(s, stream_text)


async def test_v3_delegate_survives_typing_during_the_decision(tmp_path):
    p = SlowPolicy(delegate('nearest chipotle'))
    c = make(tmp_path, p)
    await c.input(text='where is the nearest chipotle', revision=1, typing=False)
    job = asyncio.create_task(c.step()); await p.started.wait()
    await c.input(text='where is the nearest chipotle to cornell', revision=2, typing=True)
    p.release.set(); await job
    assert c.state['decisions'][-1]['outcome'] == 'executed' and tool_of(c, 0)['state'] == 'pending'


async def test_skip_of_failed_lookup_is_recorded(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('my cousin birthday'), skip(0)))
    await c.input(text='when is my cousin birthday', revision=1, typing=False)
    await c.step(); c.search.answer('my cousin birthday', None); await settle(c); await c.step()
    assert c.state['decisions'][-1]['outcome'] == 'executed'
    assert '{"action": "skip", "source": "lookup_0"' in rendered(c)


async def test_speaking_also_says_every_other_waiting_answer_together(tmp_path):
    policy = QueuePolicy(delegate('year hobbit'), delegate('moon distance'), delegate('tallest tree'), respond(1, 'about 384,400 km'))
    c = make(tmp_path, policy)
    await c.input(text='when was the hobbit published, how far is the moon, tallest tree', revision=1, typing=False)
    await c.step(); await c.step(); await c.step()
    c.search.answer('year hobbit', HOBBIT); c.search.answer('moon distance', 'The Moon is about 384,400 km away.')
    await settle(c)
    await c.step()  # tree still pending: only the ready ones are said
    cards = c.state['cards']
    assert [k['text'] for k in cards] == ['about 384,400 km', HOBBIT]
    assert cards[0]['group'] and cards[0]['group'] == cards[1]['group']
    assert [tool_of(c, i)['state'] for i in range(3)] == ['surfaced', 'surfaced', 'pending']
    assert rendered(c).count('"action": "respond"') == 2  # the model sees both as said


async def test_a_skipped_answer_is_not_said_with_the_others(tmp_path):
    policy = QueuePolicy(delegate('year hobbit'), delegate('moon distance'), skip(0, 'moved on'), respond(1, 'about 384,400 km'))
    c = make(tmp_path, policy)
    await c.input(text='when was the hobbit published, how far is the moon', revision=1, typing=False)
    await c.step(); await c.step()
    c.search.answer('year hobbit', HOBBIT); c.search.answer('moon distance', 'The Moon is about 384,400 km away.')
    await settle(c)
    await c.step(); await c.step()
    assert [k['text'] for k in c.state['cards']] == ['about 384,400 km']
