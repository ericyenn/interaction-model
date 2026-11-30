"""ModalTransport: one SGLang /generate call per decision (plan 2026-11-25-modal-serving Task 2/3)."""
import json
import math

import httpx
import pytest

from app import modal_transport as mt
from app.contracts import Snapshot, Tool
from app.trained_policy import PREFILL, TrainedPolicy
from tests.test_trained_policy import FakeRenderer, PieceTokenizer

ENV = {'MODAL_URL': 'https://x.modal.run', 'MODAL_KEY': 'wk-key123', 'MODAL_SECRET': 'ws-secret456'}


def body_for(text, first_top, finish='stop'):
    """An SGLang /generate response: `text` tokenized, then the stop token."""
    ids = PieceTokenizer().encode(text) + ([PieceTokenizer.STOP] if finish == 'stop' else [])
    return {'text': text, 'output_ids': ids,
            'meta_info': {'finish_reason': {'type': finish}, 'e2e_latency': 0.12,
                          'output_top_logprobs': [[[lp, tid, None] for tid, lp in first_top.items()]]}}


class Server:
    def __init__(self, *responses, health=(200,)):
        self.responses, self.health, self.requests = list(responses), list(health), []

    def __call__(self, request):
        if request.url.path == '/health':
            return httpx.Response(self.health.pop(0) if len(self.health) > 1 else self.health[0])
        self.requests.append(request)
        return httpx.Response(200, json=self.responses.pop(0))


def transport(monkeypatch, server):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(mt, 'get_renderer', lambda model: FakeRenderer())
    monkeypatch.setattr(mt, 'HEALTH_RETRY_S', 0)
    t = mt.ModalTransport(None, http_transport=httpx.MockTransport(server))
    return t


RESPOND = 1004  # PieceTokenizer id of 'respond'


async def decide(t, version='v3'):
    snap = Snapshot(text='x', tools=[Tool(id='t0', query='q', state='ready')])
    return await TrainedPolicy(t, version).decide(snap, 'hello')


async def test_one_request_when_sample_agrees(monkeypatch):
    srv = Server(body_for('respond", "source": "lookup_0", "text": "it was 1969"}', {RESPOND: math.log(.9), 1000: math.log(.05)}))
    d = await decide(transport(monkeypatch, srv))
    assert len(srv.requests) == 1
    assert d.selected_action == 'respond' and d.action.text == 'it was 1969'
    sent = json.loads(srv.requests[0].content)
    assert sent['input_ids'][-len(PREFILL):] == PieceTokenizer().encode(PREFILL)
    assert sent['sampling_params']['temperature'] == 0 and sent['return_logprob'] and sent['top_logprobs_num'] == 20


async def test_missing_label_gets_floor_and_loses(monkeypatch):
    t = transport(monkeypatch, Server(body_for('idle"}', {1000: math.log(.5)})))
    await t.prepare()
    scores = await t.score_names(t.prefix('hello'))
    assert scores[0] == pytest.approx(math.log(.5)) and all(s == mt.MISSING_LOGPROB for s in scores[1:])


async def test_disagreement_falls_back_to_complete(monkeypatch):
    srv = Server(body_for('skip", "source": "lookup_0", "reason": "x"}', {RESPOND: math.log(.6), 1003: math.log(.3)}),
                 body_for('", "source": "lookup_0", "text": "it was 1969"}', {}))
    d = await decide(transport(monkeypatch, srv))
    assert len(srv.requests) == 2 and d.action.text == 'it was 1969'
    assert json.loads(srv.requests[1].content)['input_ids'][-1] == RESPOND


async def test_truncated_raises(monkeypatch):
    t = transport(monkeypatch, Server(body_for('respond", "text": "aaa', {}, finish='length')))
    await t.prepare()
    with pytest.raises(ValueError, match='truncated'):
        await t.generate(t.prefix('hello'))


async def test_cold_start_retries_then_ready(monkeypatch):
    srv = Server(health=(503, 503, 200))
    t = transport(monkeypatch, srv)
    await t.prepare()
    assert t.client is not None and srv.health == [200]


async def test_missing_env_is_a_clear_error(monkeypatch):
    monkeypatch.delenv('MODAL_URL', raising=False)
    t = mt.ModalTransport(None)
    with pytest.raises(ValueError, match='MODAL_URL, MODAL_KEY and MODAL_SECRET'):
        await t.prepare()


async def test_secret_not_in_reason(monkeypatch):
    def boom(request):
        if request.url.path == '/health':
            return httpx.Response(200)
        raise httpx.ConnectError(f"failed with ws-secret456 and wk-key123")
    d = await decide(transport(monkeypatch, boom))
    assert d.outcome == 'failed' and 'secret456' not in d.reason and 'key123' not in d.reason


async def test_auth_headers_sent(monkeypatch):
    srv = Server(body_for('idle"}', {1000: 0.0}))
    await decide(transport(monkeypatch, srv))
    assert srv.requests[0].headers['Modal-Key'] == 'wk-key123' and srv.requests[0].headers['Modal-Secret'] == 'ws-secret456'


def test_backend_switch(monkeypatch):
    monkeypatch.delenv('INFERENCE_BACKEND', raising=False)
    assert mt.inference_backend() == 'tinker'
    monkeypatch.setenv('INFERENCE_BACKEND', 'modal')
    assert mt.inference_backend() == 'modal'
    monkeypatch.setenv('INFERENCE_BACKEND', 'gpu')
    with pytest.raises(ValueError):
        mt.inference_backend()


def test_controller_uses_modal_transport(monkeypatch, tmp_path):
    from app.controller import Controller
    from app.store import Store
    monkeypatch.setenv('INFERENCE_BACKEND', 'modal')
    c = Controller(Store(tmp_path / 's.sqlite'), source='tinker', prompt_version='v3')
    assert isinstance(c.policy.transport, mt.ModalTransport)


def test_run_eval_backend_flag_list_makes_no_call(tmp_path, capsys):
    from app.synth import run_eval
    rows = tmp_path / 'rows.jsonl'
    rows.write_text(json.dumps({'point_id': 'p', 'stream_text': 'x', 'gold': {'action': 'idle'}}) + '\n')
    def no_factory(*a, **k):
        raise AssertionError('no transport on --list')
    assert run_eval.main(['--eval', str(rows), '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v3',
                          '--backend', 'modal', '--list'], transport_factory=no_factory) == 0
    assert 'backend: modal' in capsys.readouterr().out


def test_run_eval_modal_needs_no_sampler_and_records_no_tinker_spend(tmp_path, monkeypatch):
    from app.synth import run_eval
    rows = tmp_path / 'rows.jsonl'
    rows.write_text(json.dumps({'point_id': 'p', 'stream_text': 'x', 'gold': {'action': 'idle'}}) + '\n')
    made, spent = [], []
    monkeypatch.setattr(run_eval, 'record_estimated_spend', lambda *a: spent.append(a))
    class Fake:
        async def prepare(self): pass
        def prefix(self, s): return [1]
        async def score_names(self, p): return [0.0, -9, -9, -9, -9, -9]
    def factory(sampler, budget):
        made.append(sampler); return Fake()
    run_eval.main(['--eval', str(rows), '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v3',
                   '--backend', 'modal', '--yes'], transport_factory=factory)
    assert made == ['modal'] and spent == []


async def test_policy_uses_the_transports_prepare_timeout():
    import asyncio
    class Slow:
        prepare_timeout_s = 0.01
        async def prepare(self): await asyncio.sleep(0.2)
    d = await TrainedPolicy(Slow(), 'v3').decide(Snapshot(text='x'), 'hello')
    assert d.outcome == 'failed'  # gave up after 0.01 s, not 45 s
    assert mt.ModalTransport(None).prepare_timeout_s > mt.WARM_TIMEOUT_S
