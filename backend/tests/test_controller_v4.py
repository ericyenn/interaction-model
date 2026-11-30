"""Controller v4: backchannel reactions (plan 2026-11-26 Task 3)."""
import asyncio

from app.contracts import Action
from tests.test_controller_v3 import QueuePolicy, delegate, make, respond, settle, rendered

BC = Action(kind='backchannel', emotion='surprise', level=3, text='wait he WHAT')
HOBBIT = 'The Hobbit was first published in 1937.'


async def test_v4_backchannel_card_and_prior_line(tmp_path):
    c = make(tmp_path, QueuePolicy(BC), version='v4')
    await c.input(text='and then my dog ate the entire wedding cake.', revision=1, typing=False)
    await c.step()
    d = c.state['decisions'][-1]
    assert (d['outcome'], d['reason']) == ('executed', 'Reacted')
    card = c.state['cards'][-1]
    assert (card['kind'], card['emotion'], card['level'], card['text']) == ('backchannel', 'surprise', 3, 'wait he WHAT')
    assert '{"action": "backchannel", "emotion": "surprise", "level": 3, "text": "wait he WHAT"}' in c.stream.render(10**9, version='v4')[0]


async def test_v4_backchannel_while_typing(tmp_path):
    c = make(tmp_path, QueuePolicy(BC), version='v4')
    await c.input(text='and then my dog ate the entire wedding cake. so', revision=1, typing=True)
    await c.step()
    assert c.state['decisions'][-1]['outcome'] == 'executed' and c.state['cards']


async def test_v4_no_followup_after_backchannel(tmp_path):
    policy = QueuePolicy(BC)
    c = make(tmp_path, policy, version='v4')
    await c.set_mode('live'); await settle(c)
    await c.input(text='and then my dog ate the entire wedding cake.', revision=1, typing=False); await settle(c)
    n = len(policy.seen)
    await asyncio.sleep(0); await settle(c)
    assert len(policy.seen) == n and len(c.state['cards']) == 1


async def test_v4_reply_card_kind(tmp_path):
    c = make(tmp_path, QueuePolicy(delegate('year hobbit'), respond(0, 'it came out in 1937')), version='v4')
    await c.input(text='when was the hobbit published', revision=1, typing=False)
    await c.step(); c.search.answer('year hobbit', HOBBIT); await settle(c); await c.step()
    assert c.state['cards'][-1]['kind'] == 'reply'
