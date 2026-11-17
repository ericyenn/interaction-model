import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.synth import spend
from app.synth.spend import NeedsApproval, OverCap, SpendLedger, estimate_cost


def test_estimate_cost_known_case():
    spend.PRICES['test-model'] = (2.0, 0.5, 10.0)
    try:
        # 1M uncached input at $2 + 1M cached at $0.5 + 0.5M output at $10
        cost = estimate_cost('test-model', 1_000_000, 500_000, cached_input_tokens=1_000_000)
    finally:
        del spend.PRICES['test-model']
    assert cost == pytest.approx(2.0 + 0.5 + 5.0)


def test_estimate_cost_unknown_model():
    with pytest.raises(KeyError):
        estimate_cost('nope', 1, 1)


def test_prices_cover_environment_models():
    for m in ('claude-fable-5-2', 'claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5'):
        assert len(spend.PRICES[m]) == 3


def test_check_over_cap(tmp_path):
    led = SpendLedger(tmp_path / 'spend.json', cap_usd=5.0)
    spend.PRICES['m'] = (1.0, 0.1, 1.0)
    try:
        led.record('m', 3_000_000, 0, 0, 'a')  # $3
    finally:
        pass
    with pytest.raises(OverCap):
        led.check(2.5)
    led.check(2.0)  # exactly at the cap is fine
    del spend.PRICES['m']


def test_check_needs_approval_over_step_limit(tmp_path):
    led = SpendLedger(tmp_path / 'spend.json', cap_usd=100.0)
    with pytest.raises(NeedsApproval):
        led.check(12.01)
    led.check(12.0)


def test_cap_checked_before_step_limit(tmp_path):
    led = SpendLedger(tmp_path / 'spend.json', cap_usd=10.0)
    with pytest.raises(OverCap):
        led.check(13.0)


def test_record_persists_and_reloads(tmp_path):
    p = tmp_path / 'd' / 'spend.json'
    spend.PRICES['m'] = (1.0, 0.1, 2.0)
    try:
        led = SpendLedger(p, cap_usd=25.0)
        c = led.record('m', 1_000_000, 1_000_000, 0, 'probe')
        assert c == pytest.approx(3.0)
        again = SpendLedger(p, cap_usd=25.0)
        assert again.spent == pytest.approx(3.0)
        data = json.loads(p.read_text())
        assert data['entries'][0]['label'] == 'probe'
    finally:
        del spend.PRICES['m']


def test_missing_file_is_empty(tmp_path):
    assert SpendLedger(tmp_path / 'none.json', cap_usd=1.0).spent == 0.0


def test_corrupt_file_raises_clear_error(tmp_path):
    p = tmp_path / 'spend.json'
    p.write_text('{not json')
    with pytest.raises(spend.CorruptLedger):
        SpendLedger(p, cap_usd=1.0)
    assert p.read_text() == '{not json'  # untouched


def test_crash_between_temp_write_and_rename_keeps_previous(tmp_path, monkeypatch):
    p = tmp_path / 'spend.json'
    spend.PRICES['m'] = (1.0, 0.1, 2.0)
    try:
        led = SpendLedger(p, cap_usd=25.0)
        led.record('m', 1_000_000, 0, 0, 'first')
        before = p.read_text()

        def boom(src, dst):
            raise KeyboardInterrupt('killed')

        monkeypatch.setattr(os, 'replace', boom)
        with pytest.raises(KeyboardInterrupt):
            led.record('m', 1_000_000, 0, 0, 'second')
        monkeypatch.undo()
        assert p.read_text() == before
        assert json.loads(before)['entries'][0]['label'] == 'first'
        assert SpendLedger(p, cap_usd=25.0).spent == pytest.approx(1.0)
    finally:
        del spend.PRICES['m']


def test_default_imports_do_not_pull_in_llm_or_anthropic():
    code = (
        'import sys, app.synth.scenarios, app.synth.spend;'
        'bad=[m for m in sys.modules if m=="anthropic" or m.startswith("anthropic.") or m=="app.synth.llm"];'
        'print(bad)'
    )
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]'


# ---- Teacher (no network: fake client factory) ----

class _Usage:
    input_tokens = 100
    output_tokens = 50
    cache_read_input_tokens = 0


class _Block:
    type = 'text'
    text = 'hello'


class _Resp:
    id = 'req_1'
    content = [_Block()]
    usage = _Usage()


class FakeClient:
    def __init__(self, fail_times=0):
        self.fail_times = fail_times
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        self.kw = kw
        if self.calls <= self.fail_times:
            raise ConnectionError('transient')
        return _Resp()


def _teacher(tmp_path, monkeypatch, client, key='sk-test-secret'):
    from app.synth.llm import Teacher
    if key is None:
        monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    else:
        monkeypatch.setenv('ANTHROPIC_API_KEY', key)
    led = SpendLedger(tmp_path / 'spend.json', cap_usd=25.0)
    return Teacher('claude-haiku-5-5', led, tmp_path / 'raw.jsonl', client_factory=lambda k: client,
                   env_path=tmp_path / 'no.env', sleep=lambda s: None), led


def test_teacher_missing_key_message_has_no_env_values(tmp_path, monkeypatch):
    from app.synth.llm import MissingKey
    monkeypatch.setenv('SOME_OTHER_SECRET', 'topsecretvalue123')
    t, _ = _teacher(tmp_path, monkeypatch, FakeClient(), key=None)
    with pytest.raises(MissingKey) as e:
        t.complete('s', 'u', 100)
    assert 'topsecretvalue123' not in str(e.value)
    assert 'ANTHROPIC_API_KEY' in str(e.value)


def test_teacher_complete_records_spend_and_logs(tmp_path, monkeypatch):
    client = FakeClient()
    t, led = _teacher(tmp_path, monkeypatch, client)
    assert t.complete('sys', 'user', 200) == 'hello'
    assert led.spent > 0
    row = json.loads((tmp_path / 'raw.jsonl').read_text().splitlines()[0])
    assert row['request_id'] == 'req_1' and row['response'] == 'hello'
    assert 'sk-test-secret' not in (tmp_path / 'raw.jsonl').read_text()


def test_teacher_retries_transient_then_succeeds(tmp_path, monkeypatch):
    client = FakeClient(fail_times=2)
    t, _ = _teacher(tmp_path, monkeypatch, client)
    assert t.complete('s', 'u', 50) == 'hello'
    assert client.calls == 3


def test_teacher_gives_up_after_three_tries_without_leaking_key(tmp_path, monkeypatch):
    client = FakeClient(fail_times=9)
    t, _ = _teacher(tmp_path, monkeypatch, client)
    with pytest.raises(Exception) as e:
        t.complete('s', 'u', 50)
    assert client.calls == 3
    assert 'sk-test-secret' not in str(e.value)


def test_teacher_refuses_when_over_cap(tmp_path, monkeypatch):
    client = FakeClient()
    t, led = _teacher(tmp_path, monkeypatch, client)
    led.cap_usd = 0.0
    with pytest.raises(OverCap):
        t.complete('s', 'u', 50)
    assert client.calls == 0


def test_check_approved_bypasses_step_limit_but_never_cap(tmp_path):
    led = SpendLedger(tmp_path / 'spend.json', cap_usd=20.0)
    led.check(15.0, approved=True)
    with pytest.raises(OverCap):
        led.check(25.0, approved=True)


def test_estimate_cost_cache_write_premium():
    spend.PRICES['t2'] = (2.0, 0.5, 10.0)
    try:
        assert estimate_cost('t2', 0, 0, cache_write_tokens=1_000_000) == pytest.approx(2.5)
    finally:
        del spend.PRICES['t2']


def test_teacher_approved_passes_step_limit_not_cap(tmp_path, monkeypatch):
    client = FakeClient()
    t, led = _teacher(tmp_path, monkeypatch, client)
    led.step_limit_usd = 0.0
    with pytest.raises(NeedsApproval):
        t.complete('s', 'u', 50)
    assert client.calls == 0
    assert t.complete('s', 'u', 50, approved=True) == 'hello'
    led.cap_usd = 0.0
    with pytest.raises(OverCap):
        t.complete('s', 'u', 50, approved=True)


def test_teacher_logs_before_recording_and_counts_cache_writes(tmp_path, monkeypatch):
    client = FakeClient()
    _Usage.cache_creation_input_tokens = 1_000_000
    try:
        t, led = _teacher(tmp_path, monkeypatch, client)

        def boom(*a, **k):
            raise OSError('disk')

        orig = led.record
        led.record = boom
        with pytest.raises(OSError):
            t.complete('s', 'u', 50)
        assert (tmp_path / 'raw.jsonl').read_text().count('req_1') == 1
        led.record = orig
        t.complete('s', 'u', 50)
        assert led.entries[-1]['cache_write_tokens'] == 1_000_000
        assert led.spent > 0.1 * 1.25  # haiku $0.10/M x 1.25
    finally:
        del _Usage.cache_creation_input_tokens


def test_teacher_does_not_retry_non_transient(tmp_path, monkeypatch):
    class BadRequest(Exception):
        status_code = 400

    class C(FakeClient):
        def create(self, **kw):
            self.calls += 1
            raise BadRequest('nope')

    c = C()
    t, _ = _teacher(tmp_path, monkeypatch, c)
    with pytest.raises(RuntimeError):
        t.complete('s', 'u', 50)
    assert c.calls == 1


def test_teacher_retries_429_and_5xx(tmp_path, monkeypatch):
    class Rate(Exception):
        status_code = 429

    class C(FakeClient):
        def create(self, **kw):
            self.calls += 1
            if self.calls < 3:
                raise Rate('slow')
            return _Resp()

    c = C()
    t, _ = _teacher(tmp_path, monkeypatch, c)
    assert t.complete('s', 'u', 50) == 'hello'
