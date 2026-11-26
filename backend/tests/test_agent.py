"""The answer agent that replaces Brave for v3 delegates (plan 2026-11-25 Task 2)."""
from types import SimpleNamespace

from app.agent import ANSWER_MAX_TOKENS, SYSTEM, AnswerAgent, prompt_messages
from app.contracts import Card, Tool
class Store:  # the agent only reaches the store through request(), which these tests replace
    pass


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids)


class FakeRenderer:
    tokenizer = FakeTokenizer()

    def build_generation_prompt(self, messages):
        return SimpleNamespace(to_ints=lambda: [ord(c) for c in messages[-1]['content']])


def agent_returning(text=None, exc=None):
    a = AnswerAgent(Store())
    a.renderer, a.tokenizer, a.stop_ids = FakeRenderer(), FakeTokenizer(), {0}
    a.client = object()
    a.calls = []

    async def request(tokens, max_tokens, **kw):
        a.calls.append((tokens, max_tokens))
        if exc:
            raise exc
        seq = SimpleNamespace(tokens=[ord(c) for c in text] + [0], stop_reason='stop')
        return SimpleNamespace(sequences=[seq])
    a.request = request
    return a


async def test_answer_ready():
    a = agent_returning('  The Hobbit was first published in 1937.  ')
    t = await a.search(Tool(query='year the hobbit was published'))
    assert (t.state, t.answer, t.provenance) == ('ready', 'The Hobbit was first published in 1937.', 'model')
    assert a.calls[0][1] == ANSWER_MAX_TOKENS


async def test_not_found_is_failed():
    t = await agent_returning('Not found.').search(Tool(query='my cousin\'s birthday'))
    assert t.state == 'failed' and t.answer == ''


async def test_empty_is_failed():
    assert (await agent_returning('   ').search(Tool(query='q'))).state == 'failed'


async def test_error_is_failed_without_key(monkeypatch):
    monkeypatch.setenv('TINKER_API_KEY', 'tml-secret123')
    t = await agent_returning(exc=RuntimeError('boom tml-secret123')).search(Tool(query='q'))
    assert t.state == 'failed' and 'secret' not in t.reason


def test_prompt_has_task():
    m = prompt_messages('distance to the moon')
    assert m[0] == {'role': 'system', 'content': SYSTEM} and m[-1] == {'role': 'user', 'content': 'distance to the moon'}


def test_contract_fields():
    assert Tool(query='q', provenance='model', answer='a').answer == 'a'
    assert Card(id='c', text='t', query='q').query == 'q'
