import asyncio
import math
from decimal import Decimal, InvalidOperation
from types import SimpleNamespace

import pytest

from app.contract import PROMPT_CAP_TOKENS
from app.contracts import ACTIONS, Snapshot, Tool
from app.stream import StreamBuilder
from app.trained_policy import PREFILL, PROMPT_TOKEN_CAP, TrainedPolicy, TrainedTransport


def logprobs(winner):
    return [math.log(.9) if name == winner else math.log(.02) for name in ACTIONS]


class FakeTransport:
    def __init__(self, completion, winner='mark'):
        self.completion = completion
        self.winner = winner
        self.calls = []

    async def prepare(self):
        self.calls.append('prepare')

    def prefix(self, stream_text):
        assert stream_text == 'STREAM'
        return [1, 2, 3]

    async def score_names(self, prefix):
        assert prefix == [1, 2, 3]
        self.calls.append('score')
        return logprobs(self.winner)

    async def complete(self, prefix, name):
        assert prefix == [1, 2, 3]
        self.calls.append(('complete', name))
        if isinstance(self.completion, Exception):
            raise self.completion
        return self.completion


MARK_UM = '{"action": "mark", "kind": "filler", "span": "um", "style": "highlight"}'


async def decide(transport, text='😀 um ok', **snapshot):
    return await TrainedPolicy(transport).decide(Snapshot(text=text, **snapshot), 'STREAM')


async def test_winner_is_scored_then_completed_with_name_prefilled():
    transport = FakeTransport(MARK_UM)
    decision = await decide(transport)
    assert transport.calls == ['prepare', 'score', ('complete', 'mark')]
    assert decision.selected_action == 'mark'
    assert decision.scores.provenance == 'tinker'
    assert decision.scores.probabilities['mark'] == pytest.approx(.9 / 1.0)
    assert (decision.action.kind, decision.action.start, decision.action.end, decision.action.quote) == ('mark', 3, 5, 'um')
    assert decision.action.category == 'filler'
    assert decision.outcome == 'pending' and decision.provenance == 'tinker'


async def test_idle_winner_skips_the_paid_completion():
    transport = FakeTransport(AssertionError('idle must not be completed'), winner='idle')
    decision = await decide(transport)
    assert transport.calls == ['prepare', 'score']
    assert decision.selected_action == 'idle'
    assert decision.action.kind == 'idle'
    assert decision.outcome == 'pending'


async def test_output_with_prose_or_code_fence_still_parses():
    decision = await decide(FakeTransport(f'Here you go:\n```json\n{MARK_UM}\n```'))
    assert decision.action.kind == 'mark' and decision.outcome == 'pending'


async def test_invalid_json_is_a_visible_failed_decision():
    decision = await decide(FakeTransport('{"action": "mark", "kind": "filler", "span": '))
    assert decision.action is None
    assert decision.outcome == 'failed'
    assert decision.selected_action == 'mark'
    assert 'not a valid action' in decision.reason


async def test_completion_that_changes_the_action_fails():
    decision = await decide(FakeTransport('{"action": "respond", "text": "hi"}'))
    assert decision.action is None and decision.outcome == 'failed'
    assert decision.selected_action == 'mark'
    assert 'changed the selected action' in decision.reason


async def test_unmappable_action_is_a_failed_decision():
    decision = await decide(FakeTransport('{"action": "mark", "kind": "filler", "span": "uh", "style": "highlight"}'))
    assert decision.action is None and decision.outcome == 'failed'
    assert 'does not occur' in decision.reason


@pytest.mark.parametrize('exc', [RuntimeError('401 for key tml-secret-123'), ValueError('bad key tml-secret')])
async def test_error_message_never_contains_the_key(exc, monkeypatch):
    monkeypatch.setenv('TINKER_API_KEY', 'tml-secret-123')
    decision = await decide(FakeTransport(exc))
    assert decision.outcome == 'failed' and decision.action is None
    assert decision.reason
    assert 'tml-secret' not in decision.reason


# --- TrainedTransport ---------------------------------------------------------

class PieceTokenizer:
    """Whole action names (and `int` + `egrate`) are single tokens; everything else is one per char."""

    PIECES = ['idle', 'mark', 'delegate', 'skip', 'respond', 'back', 'channel']  # backchannel = two pieces
    STOP = 9999

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            piece = next((p for p in self.PIECES if text.startswith(p, i)), None)
            if piece:
                out.append(1000 + self.PIECES.index(piece))
                i += len(piece)
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, ids, skip_special_tokens=False):
        return ''.join('' if t == self.STOP else self.PIECES[t - 1000] if t >= 1000 else chr(t) for t in ids)


class FakeRenderer:
    """One token per character of the user message plus the prefill."""

    def __init__(self):
        self.tokenizer = PieceTokenizer()

    def build_generation_prompt(self, messages, prefill=None):
        assert messages[0]['role'] == 'system' and messages[1]['role'] == 'user'
        tokens = [ord('x')] * len(messages[1]['content']) + self.tokenizer.encode(prefill)
        return SimpleNamespace(to_ints=lambda: tokens)

    def get_stop_sequences(self):
        return [PieceTokenizer.STOP]


class Store:
    def reserve(self, request_id, upper):
        pass


def ready_transport(cls=TrainedTransport):
    transport = cls(Store())
    transport.renderer = FakeRenderer()
    transport.tokenizer = transport.renderer.tokenizer
    transport.stop_ids = {PieceTokenizer.STOP}
    transport.client = object()
    return transport


async def test_score_names_scores_first_name_tokens_in_action_order():
    class Scoring(TrainedTransport):
        async def score(self, prefix, labels):
            self.seen = (prefix, labels)
            return logprobs('idle')
    transport = ready_transport(Scoring)
    prefix = transport.prefix('hello')
    assert prefix[-len(PREFILL):] == transport.tokenizer.encode(PREFILL)
    assert await transport.score_names(prefix) == logprobs('idle')
    assert transport.seen == (prefix, [1000, 1001, 1002, 1003, 1004, 1005])


async def test_complete_prefills_every_name_token_and_stops_at_end_token():
    class Completing(TrainedTransport):
        async def request(self, tokens, max_tokens, **kwargs):
            self.sent = tokens
            body = self.tokenizer.encode('", "emotion": "joy", "level": 2, "text": "ha"}')
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=body + [PieceTokenizer.STOP, 65], stop_reason='stop')])
    transport = ready_transport(Completing)
    prefix = transport.prefix('hello')
    text = await transport.complete(prefix, 'backchannel')
    assert transport.sent == prefix + [1005, 1006]
    assert text == '{"action": "backchannel", "emotion": "joy", "level": 2, "text": "ha"}'


async def test_truncated_completion_raises():
    class Truncated(TrainedTransport):
        async def request(self, tokens, max_tokens, **kwargs):
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[ord('"')], stop_reason='length')])
    transport = ready_transport(Truncated)
    with pytest.raises(ValueError, match='truncated'):
        await transport.complete(transport.prefix('hello'), 'mark')


def long_stream(chunks, size):
    builder = StreamBuilder(now=iter(range(10_000)).__next__)
    text = ''
    for i in range(chunks):
        text += ('' if not text else ' ') + chr(ord('a') + i % 26) * size
        builder.observe(text, typing=True)
    return builder, text


def test_prompt_cap_is_3000_tokens():
    assert PROMPT_TOKEN_CAP == PROMPT_CAP_TOKENS == 3000


def test_over_cap_prompt_is_trimmed_to_fit():
    builder, text = long_stream(chunks=40, size=40)
    transport = ready_transport()
    stream_text, prefix, dropped = transport.fit(builder.render)
    assert dropped is True
    assert len(prefix) + 1 <= PROMPT_CAP_TOKENS
    assert 'index=0 ' in stream_text and 'index=39 ' in stream_text
    assert f'<current_text>\n{text}\n</current_text>' in stream_text


def test_prompt_over_the_cap_is_rejected():
    transport = ready_transport()
    with pytest.raises(ValueError, match='3,000'):
        transport.prefix('y' * PROMPT_TOKEN_CAP)


def test_cap_rerenders_dropping_oldest_events_but_keeps_current_text():
    builder, text = long_stream(chunks=20, size=100)  # ~2k chars of text, ~5k rendered
    full, _ = builder.render(10**9)
    transport = ready_transport()
    with pytest.raises(ValueError, match='3,000'):
        transport.prefix(full)
    stream_text, prefix, dropped = transport.fit(builder.render)
    assert dropped is True
    assert len(stream_text) < len(full)
    assert len(prefix) + 1 <= PROMPT_TOKEN_CAP
    assert f'<current_text>\n{text}\n</current_text>' in stream_text


def test_cap_fails_visibly_when_current_text_alone_cannot_fit():
    builder, _ = long_stream(chunks=1, size=PROMPT_TOKEN_CAP)
    transport = ready_transport()
    with pytest.raises(ValueError, match='current text alone exceeds the 3,000-token'):
        transport.fit(builder.render)


async def test_policy_fits_a_renderer_then_fails_visibly_when_text_cannot_fit():
    class Scoring(TrainedTransport):
        async def prepare(self):
            pass
        async def score(self, prefix, labels):
            raise AssertionError('No paid call for a prompt that cannot fit')
    builder, _ = long_stream(chunks=1, size=PROMPT_TOKEN_CAP)
    decision = await TrainedPolicy(ready_transport(Scoring)).decide(Snapshot(), builder.render)
    assert decision.outcome == 'failed' and decision.action is None and decision.scores is None
    assert 'current text alone exceeds the 3,000-token' in decision.reason


async def test_policy_rejects_an_over_cap_string_without_a_paid_call():
    class Scoring(TrainedTransport):
        async def prepare(self):
            pass
        async def score(self, prefix, labels):
            raise AssertionError('No paid call for an over-cap prompt')
    decision = await TrainedPolicy(ready_transport(Scoring)).decide(Snapshot(), 'y' * PROMPT_TOKEN_CAP)
    assert decision.outcome == 'failed' and '3,000' in decision.reason


# --- prepare ------------------------------------------------------------------

def forbid_network(monkeypatch):
    import tinker
    import app.trained_policy as module

    def no_service(**kwargs):
        raise AssertionError('No sampling client may be created')

    async def no_access(self):
        raise AssertionError('No access check without a sampler path')

    monkeypatch.setattr(tinker, 'ServiceClient', no_service)
    monkeypatch.setattr(TrainedTransport, 'check_access', no_access)
    monkeypatch.setattr(module, 'get_renderer', lambda model: (_ for _ in ()).throw(AssertionError('no renderer')))


@pytest.mark.parametrize('path', [None, '', 'Qwen/Qwen3.6-35B-A3B', '/tmp/weights'])
async def test_missing_sampler_path_fails_closed_without_fallback(path, monkeypatch):
    monkeypatch.setenv('TINKER_API_KEY', 'tml-test-placeholder')
    if path is None:
        monkeypatch.delenv('TINKER_SAMPLER_PATH', raising=False)
    else:
        monkeypatch.setenv('TINKER_SAMPLER_PATH', path)
    forbid_network(monkeypatch)
    transport = TrainedTransport(Store())
    with pytest.raises(ValueError, match='TINKER_SAMPLER_PATH'):
        await transport.prepare()
    assert transport.client is None


async def test_wrong_base_model_fails_closed(monkeypatch):
    monkeypatch.setenv('TINKER_API_KEY', 'tml-test-placeholder')
    monkeypatch.setenv('TINKER_SAMPLER_PATH', 'tinker://run/sampler_weights/final')
    monkeypatch.setenv('TINKER_BASE_MODEL', 'Qwen/Qwen3.5-4B')
    forbid_network(monkeypatch)
    with pytest.raises(ValueError, match='TINKER_BASE_MODEL'):
        await TrainedTransport(Store()).prepare()


async def test_prepare_creates_adapter_client_with_trained_prices(monkeypatch):
    import tinker
    import app.trained_policy as module
    monkeypatch.setenv('TINKER_API_KEY', 'tml-test-placeholder')
    monkeypatch.setenv('TINKER_SAMPLER_PATH', 'tinker://run/sampler_weights/final')
    monkeypatch.delenv('TINKER_BASE_MODEL', raising=False)
    sampler = object()
    seen = {}

    class Service:
        def __init__(self, *, api_key):
            assert api_key == 'tml-test-placeholder'

        async def create_sampling_client(self, *, model_path, base_model, retry_config):
            seen['client'] = (model_path, base_model, retry_config.enable_retry_logic)
            return sampler

    async def prices(model):
        seen['prices'] = model
        return (Decimal('.45'), Decimal('1.335'))

    async def access(self):
        seen['access'] = True

    monkeypatch.setattr(tinker, 'ServiceClient', Service)
    monkeypatch.setattr(module, 'load_prices', prices)
    monkeypatch.setattr(module, 'get_renderer', lambda model: FakeRenderer())
    monkeypatch.setattr(TrainedTransport, 'check_access', access)
    transport = TrainedTransport(Store())
    await transport.prepare()
    assert transport.client is sampler
    assert seen == {'access': True, 'prices': 'Qwen/Qwen3.6-35B-A3B',
                    'client': ('tinker://run/sampler_weights/final', 'Qwen/Qwen3.6-35B-A3B', False)}
    assert transport.prices == (Decimal('.45'), Decimal('1.335'))
    assert transport.stop_ids == {PieceTokenizer.STOP}
    assert isinstance(transport.tokenizer, PieceTokenizer)


@pytest.mark.parametrize('exc', [ValueError('missing tml-secret'), KeyError('prefill tml-secret'), InvalidOperation('tml-secret')])
async def test_price_errors_become_key_free_value_errors(exc, monkeypatch):
    import app.trained_policy as module
    monkeypatch.setenv('TINKER_API_KEY', 'tml-secret')
    monkeypatch.setenv('TINKER_SAMPLER_PATH', 'tinker://run/sampler_weights/final')
    monkeypatch.delenv('TINKER_BASE_MODEL', raising=False)

    async def prices(model):
        raise exc

    async def access(self):
        pass

    monkeypatch.setattr(module, 'load_prices', prices)
    monkeypatch.setattr(TrainedTransport, 'check_access', access)
    with pytest.raises(ValueError) as info:
        await TrainedTransport(Store()).prepare()
    assert type(info.value) is ValueError
    assert 'pricing' in str(info.value).lower() and 'tml-secret' not in str(info.value)


def test_safe_reason_redacts_whole_key_tokens_only_and_hides_unicode_errors():
    from app.trained_policy import safe_reason
    assert safe_reason(ValueError('html-x and tml-abc123')) == 'html-x and [redacted]'
    reason = safe_reason(UnicodeDecodeError('utf-8', b'SECRET', 0, 1, 'bad'))
    assert 'SECRET' not in reason and reason.endswith('scoring or completion unavailable')


async def test_prepare_imports_the_tinker_modules_off_the_event_loop(monkeypatch):
    # `import tinker` takes about a second; done on the loop it stalls POST /events.
    import importlib
    import app.trained_policy as module
    monkeypatch.setenv('TINKER_API_KEY', 'tml-test-placeholder')
    monkeypatch.setenv('TINKER_SAMPLER_PATH', 'tinker://run/sampler_weights/final')
    monkeypatch.delenv('TINKER_BASE_MODEL', raising=False)
    threaded = []
    real_to_thread = asyncio.to_thread

    async def to_thread(fn, *args, **kwargs):
        threaded.append((fn, args))
        return await real_to_thread(fn, *args, **kwargs)

    async def access(self):
        raise RuntimeError('stop before any network call')

    monkeypatch.setattr(module.asyncio, 'to_thread', to_thread)
    monkeypatch.setattr(TrainedTransport, 'check_access', access)
    with pytest.raises(RuntimeError, match='stop before'):
        await TrainedTransport(Store()).prepare()
    imported = {args[0] for fn, args in threaded if fn is importlib.import_module}
    assert {'tinker.lib.retry_handler', 'tinker.lib.base_url'} <= imported


# --- prompt version and multi-span marks ------------------------------------------

MARK_TWO = '{"action": "mark", "kind": "filler", "spans": ["um", "uh"], "style": "highlight"}'


async def test_multi_span_completion_gives_several_actions_and_first_is_action():
    decision = await decide(FakeTransport(MARK_TWO), text='um so uh')
    assert [a.quote for a in decision.actions] == ['um', 'uh']
    assert decision.action == decision.actions[0]


async def test_dropped_span_reason_is_kept_on_the_decision():
    decision = await decide(FakeTransport(MARK_TWO), text='um so')
    assert [a.quote for a in decision.actions] == ['um'] and 'does not occur' in decision.reason


async def test_policy_version_selects_the_system_prompt():
    from app.schema import system_prompt
    seen = []

    class Spy(FakeRenderer):
        def build_generation_prompt(self, messages, prefill=None):
            seen.append(messages[0]['content'])
            return super().build_generation_prompt(messages, prefill)

    for version in ('v1', 'v2'):
        transport = ready_transport()
        transport.renderer = Spy()
        TrainedPolicy(transport, prompt_version=version)
        assert transport.prompt_version == version
        transport.prefix('hello')
        assert seen[-1] == system_prompt(version)
    assert seen[0] != seen[1]


def test_unknown_policy_version_raises():
    with pytest.raises(ValueError):
        TrainedPolicy(FakeTransport(MARK_UM), prompt_version='v9')


async def test_mark_completion_budget_covers_eight_spans():
    budgets = []

    class Recording(TrainedTransport):
        async def request(self, tokens, max_tokens, **kwargs):
            budgets.append(max_tokens)
            body = self.tokenizer.encode('", "kind": "f", "spans": ["a"], "style": "highlight"}')
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=body + [PieceTokenizer.STOP], stop_reason='stop')])
    transport = ready_transport(Recording)
    await transport.complete(transport.prefix('hello'), 'mark')
    assert budgets[-1] >= 320


async def test_complete_from_prefills_the_given_head_and_returns_the_whole_action():
    class Completing(TrainedTransport):
        async def request(self, tokens, max_tokens, **kwargs):
            self.sent = tokens
            body = self.tokenizer.encode('it was 1947"}')
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=body + [PieceTokenizer.STOP], stop_reason='stop')])
    transport = ready_transport(Completing)
    prefix = transport.prefix('hello')
    head = 'respond", "source": "lookup_0", "text": "'
    text = await transport.complete_from(prefix, head)
    assert transport.sent == prefix + transport.tokenizer.encode(head)
    assert text == '{"action": "respond", "source": "lookup_0", "text": "it was 1947"}'
