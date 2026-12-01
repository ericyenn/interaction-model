"""The trained transport warms up in the background when a tinker session is created or
restored, so the first decision does not pay the cold start. No network: the transport is fake."""
import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app import controller as controller_module, main
from app.controller import Controller
from app.main import create_app


class FakeTransport:
    """Stands in for TrainedTransport: prepare does its (fake) work once, like the real one."""
    made = []

    def __init__(self, store):
        self.loads = 0
        self.calls = 0
        self.ready = False
        self.cancelled = False
        self.gate = None  # an asyncio.Event makes the load block until set (or cancelled)
        FakeTransport.made.append(self)

    async def prepare(self):
        self.calls += 1
        if self.ready:
            return
        self.loads += 1
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.ready = True

    def fit(self, render):
        text, dropped = render(10**9)
        return text, [1, 2, 3], dropped

    def prefix(self, stream_text):
        return [1, 2, 3]

    async def score_names(self, prefix):
        return [-.1, -3, -4, -5, -6, -7]  # idle wins; idle needs no completion


@pytest.fixture
def app_with_fake(tmp_path, monkeypatch):
    FakeTransport.made = []
    monkeypatch.setattr(controller_module, 'TrainedTransport', FakeTransport)
    return tmp_path / 'state.sqlite'


def until(check, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(.01)
    raise AssertionError('condition not reached')


def test_a_new_tinker_session_prepares_once_before_any_decision(app_with_fake):
    with TestClient(create_app(app_with_fake)) as client:
        sid = client.post('/api/sessions', json={'source': 'tinker'}).json()['id']
        [transport] = FakeTransport.made
        until(lambda: transport.ready)
        assert transport.loads == 1
        assert client.get(f'/api/sessions/{sid}').json()['decisions'] == []
        client.post(f'/api/sessions/{sid}/events', json={'text': 'hello there', 'revision': 1, 'typing': False})
        state = client.post(f'/api/sessions/{sid}/step').json()
        assert state['decisions'][-1]['selected_action'] == 'idle'
        assert state['decisions'][-1]['outcome'] == 'executed'
        assert transport.loads == 1 and transport.calls > 1  # the decision found it ready


def test_a_fixture_session_does_not_warm_up(app_with_fake):
    with TestClient(create_app(app_with_fake)) as client:
        client.post('/api/sessions', json={'source': 'fixture'})
        assert FakeTransport.made == []


def test_a_restored_tinker_session_warms_up_again(app_with_fake):
    with TestClient(create_app(app_with_fake)) as client:
        sid = client.post('/api/sessions', json={'source': 'tinker'}).json()['id']
        until(lambda: FakeTransport.made[0].ready)
    with TestClient(create_app(app_with_fake)) as client:
        client.get(f'/api/sessions/{sid}')
        assert len(FakeTransport.made) == 2
        until(lambda: FakeTransport.made[1].ready)
        assert FakeTransport.made[1].loads == 1


def test_close_cancels_the_warm_up(app_with_fake, monkeypatch):
    made = []
    real = main.Controller

    def factory(store, source, state=None, **kw):
        made.append(real(store, source=source, state=state, **kw))
        return made[-1]

    monkeypatch.setattr(main, 'Controller', factory)
    real_init = FakeTransport.__init__

    def blocking(self, store):
        real_init(self, store)
        self.gate = asyncio.Event()  # never set: the load hangs

    monkeypatch.setattr(FakeTransport, '__init__', blocking)
    with TestClient(create_app(app_with_fake)) as client:
        sid = client.post('/api/sessions', json={'source': 'tinker'}).json()['id']
        [transport] = FakeTransport.made
        until(lambda: transport.loads == 1)
        assert client.delete(f'/api/sessions/{sid}').status_code == 200
        until(lambda: transport.cancelled)
        assert made[0].warmer.cancelled()


async def test_warm_up_swallows_errors(tmp_path):
    from app.store import Store

    class Broken(FakeTransport):
        async def prepare(self):
            raise ValueError('Set TINKER_API_KEY locally to use live Tinker')

    class Policy:
        transport = Broken(None)

        async def decide(self, s, stream_text):
            raise AssertionError('no decision expected')

    c = Controller(Store(tmp_path / 'state.sqlite'), source='tinker', policy=Policy())
    c.warm()
    await asyncio.wait_for(c.warmer, 1)  # finishes without raising
    assert c.state['decisions'] == []
    await c.close()


def test_a_session_without_a_source_uses_the_trained_checkpoint(app_with_fake, monkeypatch):
    monkeypatch.delenv('MODEL_SOURCE', raising=False)
    with TestClient(create_app(app_with_fake)) as client:
        assert client.post('/api/sessions', json={}).json()['source'] == 'tinker'


def test_model_source_env_can_force_the_fixture_for_keyless_runs(app_with_fake, monkeypatch):
    monkeypatch.setenv('MODEL_SOURCE', 'fixture')
    with TestClient(create_app(app_with_fake)) as client:
        assert client.post('/api/sessions', json={}).json()['source'] == 'fixture'
        assert FakeTransport.made == []
