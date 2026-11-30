import json
import os
import sys

import pytest

from app.synth import spend
from app.synth.spend import SpendLedger
from app.synth.train import train_sft

FAKE_KEY = 'tml-FAKE-KEY-should-never-print-123'


def words(messages):
    return sum(len(m['content'].split()) for m in messages)


def write_train(path, n=3):
    rows = []
    for i in range(n):
        rows.append({'id': f'e{i}', 'kind': 'interaction', 'tag': 't', 'messages': [
            {'role': 'system', 'content': 'sys prompt'},
            {'role': 'user', 'content': ' '.join(['w'] * (i + 2))},
            {'role': 'assistant', 'content': '{"action":"idle"}'}]})
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    ledger = tmp_path / 'spend.json'
    monkeypatch.setattr(train_sft, 'LEDGER_PATH', ledger)
    monkeypatch.setattr(train_sft, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setenv('TINKER_API_KEY', FAKE_KEY)
    calls = []

    def fake_training(args, progress=None):
        calls.append(args)
        return {'sampler_path': 'tinker://abc:train:0/sampler_weights/final',
                'state_path': 'tinker://abc:train:0/weights/final'}
    monkeypatch.setattr(train_sft, 'run_training', fake_training)
    monkeypatch.setattr(train_sft, 'default_token_counter',
                        lambda model: (_ for _ in ()).throw(AssertionError('real tokenizer used')))
    # a tinker import reached by mistake must blow up
    monkeypatch.setitem(sys.modules, 'tinker', None)
    return tmp_path, ledger, calls


def cli(tmp_path, capsys, *extra, counter=words, eval_rows=()):
    train = tmp_path / 'train.jsonl'
    if not train.exists():
        write_train(train)
    put(tmp_path / 'eval.jsonl', list(eval_rows))
    train_sft.TOKEN_COUNTER_OVERRIDE = counter
    try:
        code = train_sft.main(['--train', str(train), '--eval', str(tmp_path / 'eval.jsonl'),
                               '--log_path', str(tmp_path / 'logs' / 'run1'), *extra])
    finally:
        train_sft.TOKEN_COUNTER_OVERRIDE = None
    out = capsys.readouterr()
    return code, out.out + out.err


def test_estimate_run_hand_count(tmp_path):
    p = write_train(tmp_path / 't.jsonl')
    # words per example: 2 (sys prompt) ... counter counts 'sys prompt'(2) + user(2,3,4) + 1 assistant
    per = [2 + 2 + 1, 2 + 3 + 1, 2 + 4 + 1]
    r = train_sft.estimate_run(p, 2, 'Qwen/Qwen3.6-35B-A3B', token_counter=words)
    assert r['examples'] == 3
    assert r['tokens'] == sum(per)
    assert r['usd'] == pytest.approx(sum(per) * 2 * 1.177 / 1e6)
    assert r['approximate'] is False


def test_estimate_run_splits_multi_turn(tmp_path):
    p = tmp_path / 't.jsonl'
    p.write_text(json.dumps({'id': 'x', 'messages': [
        {'role': 'user', 'content': 'a b'}, {'role': 'assistant', 'content': 'c'},
        {'role': 'user', 'content': 'd'}, {'role': 'assistant', 'content': 'e f'}]}) + '\n')
    r = train_sft.estimate_run(p, 1, 'Qwen/Qwen3.5-4B', token_counter=words)
    assert r['examples'] == 2  # one per assistant reply, like the training loop
    assert r['tokens'] == 3 + 6
    assert r['usd'] == pytest.approx(9 * 0.737 / 1e6)


def test_approximate_flag_labels_result(tmp_path):
    p = write_train(tmp_path / 't.jsonl')
    r = train_sft.estimate_run(p, 1, 'Qwen/Qwen3.6-35B-A3B', approximate=True)
    assert r['approximate'] is True
    assert r['tokens'] == sum(
        -(-(len('sys prompt') + len(' '.join(['w'] * (i + 2))) + len('{"action":"idle"}')) // 4) for i in range(3))


def test_tokenizer_unavailable_is_a_clear_error(tmp_path, monkeypatch):
    p = write_train(tmp_path / 't.jsonl')

    def boom(model):
        raise OSError('no network')
    monkeypatch.setattr(train_sft, '_load_renderer', boom)
    with pytest.raises(train_sft.TokenizerUnavailable, match='chars-per-token-estimate'):
        train_sft.estimate_run(p, 1, 'Qwen/Qwen3.6-35B-A3B')


def test_tinker_prices_table_and_anthropic_prices_untouched():
    assert spend.TINKER_PRICES['Qwen/Qwen3.6-35B-A3B'] == {'prefill': 0.45, 'sample': 1.335, 'train': 1.177}
    assert spend.TINKER_PRICES['Qwen/Qwen3.5-4B'] == {'prefill': 0.33, 'sample': 1.005, 'train': 0.737}
    assert all(len(v) == 3 for v in spend.PRICES.values())


def test_estimate_only_exits_0_no_call_no_logdir(env, capsys):
    tmp_path, ledger, calls = env
    code, out = cli(tmp_path, capsys, '--estimate-only')
    assert code == 0
    assert calls == []
    assert not (tmp_path / 'logs').exists()
    assert not ledger.exists()
    assert 'examples' in out and 'tokens' in out and 'USD' in out and 'approximate' in out
    assert FAKE_KEY not in out


def test_no_total_cap_by_default():
    from app.synth.train import train_sft
    assert train_sft.TINKER_CAP_USD == float('inf')


def test_over_cap_with_spend_exits_2_before_call(env, capsys, monkeypatch):
    """The cap mechanism still refuses when a cap is set (the default is now no cap)."""
    from app.synth.train import train_sft
    monkeypatch.setattr(train_sft, 'TINKER_CAP_USD', 25.0)
    tmp_path, ledger, calls = env
    SpendLedger(ledger, 25.0).record_usd('tinker:earlier', 24.99999)
    code, out = cli(tmp_path, capsys, counter=lambda m: 1_000_000)
    assert code == 2
    assert calls == []
    assert 'cap' in out
    assert not (tmp_path / 'logs').exists()


def test_non_tinker_spend_does_not_count(env, capsys):
    tmp_path, ledger, calls = env
    SpendLedger(ledger, 25.0).record_usd('teacher:labels', 24.0)
    code, _ = cli(tmp_path, capsys)
    assert code == 0 and len(calls) == 1


def test_over_step_limit_needs_approval(env, capsys):
    tmp_path, ledger, calls = env
    big = lambda m: 2_000_000  # 3*2M*2*1.177/1e6 = $14.1, under the $25 cap, over $12
    code, out = cli(tmp_path, capsys, counter=big)
    assert code == 3 and calls == []
    assert 'approved' in out
    code, out = cli(tmp_path, capsys, '--approved', counter=big)
    assert code == 0 and len(calls) == 1


def test_run_records_run_json_and_ledger(env, capsys):
    tmp_path, ledger, calls = env
    code, out = cli(tmp_path, capsys, '--rank', '16')
    assert code == 0
    assert calls[0].rank == 16 and calls[0].model == 'Qwen/Qwen3.6-35B-A3B'
    run = json.loads((tmp_path / 'runs' / 'run1' / 'run.json').read_text())
    assert run['sampler_path'] == 'tinker://abc:train:0/sampler_weights/final'
    assert run['config']['rank'] == 16 and run['estimate']['examples'] == 3
    entries = json.loads(ledger.read_text())['entries']
    assert entries[-1]['label'] == 'tinker:run1'
    assert entries[-1]['cost_usd'] == pytest.approx(run['estimate']['usd'])
    assert FAKE_KEY not in out


def crashing(steps_done, total=10):
    def fail(args, progress=None):
        progress.total_steps = total
        progress.steps_done = steps_done
        raise RuntimeError('boom')
    return fail


def test_crash_before_first_step_records_nothing(env, capsys, monkeypatch):
    tmp_path, ledger, _ = env
    monkeypatch.setattr(train_sft, 'run_training', crashing(0))
    with pytest.raises(RuntimeError):
        cli(tmp_path, capsys)
    assert not ledger.exists()
    assert not (tmp_path / 'runs' / 'run1' / 'run.json').exists()


def test_crash_after_steps_records_pro_rata_partial(env, capsys, monkeypatch):
    tmp_path, ledger, _ = env
    monkeypatch.setattr(train_sft, 'run_training', crashing(3))
    with pytest.raises(RuntimeError):
        cli(tmp_path, capsys, counter=lambda m: 100_000)
    est = 3 * 100_000 * 2 * 1.177 / 1e6
    entries = json.loads(ledger.read_text())['entries']
    assert [e['label'] for e in entries] == ['tinker:run1:partial']
    assert entries[0]['cost_usd'] == pytest.approx(est * 3 / 10)
    assert entries[0]['cost_usd'] > 0
    # the partial spend counts toward the next cap check
    assert SpendLedger(ledger, 25.0).spent_with_prefix('tinker:') > 0


def test_ledger_write_failure_prints_record_and_exits_nonzero(env, capsys, monkeypatch):
    tmp_path, ledger, _ = env

    def broken(self, label, cost_usd, model='tinker'):
        raise OSError('disk full')
    monkeypatch.setattr(SpendLedger, 'record_usd', broken)
    code, out = cli(tmp_path, capsys)
    assert code != 0
    assert 'tinker:run1' in out and 'add by hand' in out and 'USD' in out
    assert FAKE_KEY not in out


def test_ledger_written_before_run_json(env, capsys, monkeypatch):
    tmp_path, ledger, _ = env
    order = []
    orig = SpendLedger.record_usd

    def spy(self, *a, **k):
        order.append(('ledger', (tmp_path / 'runs' / 'run1' / 'run.json').exists()))
        return orig(self, *a, **k)
    monkeypatch.setattr(SpendLedger, 'record_usd', spy)
    cli(tmp_path, capsys)
    assert order == [('ledger', False)]


def row(i, kind='interaction', **extra):
    return {'id': i, 'kind': kind, 'tag': 't', 'messages': [
        {'role': 'user', 'content': 'u'}, {'role': 'assistant', 'content': 'a'}], **extra}


def put(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


@pytest.mark.parametrize('bad, reason', [
    (row('bad1', 'interaction_eval'), 'kind'),
    (row('bad1', 'weird'), 'kind'),
    (row('bad1', session_kind='real'), 'real'),
    ({'id': 'bad1', 'messages': row('x')['messages']}, 'kind'),
])
def test_hygiene_rejects_bad_train_rows(env, capsys, bad, reason):
    tmp_path, _, calls = env
    put(tmp_path / 'train.jsonl', [row('ok1'), bad])
    for extra in ((), ('--estimate-only',)):
        code, out = cli(tmp_path, capsys, *extra)
        assert code == 5 and calls == []
        assert 'bad1' in out and reason in out


def test_hygiene_rejects_train_eval_overlap(env, capsys):
    tmp_path, _, calls = env
    put(tmp_path / 'train.jsonl', [row('a'), row('shared', 'general')])
    code, out = cli(tmp_path, capsys, '--estimate-only', eval_rows=[row('shared', 'interaction_eval')])
    assert code == 5 and calls == [] and 'shared' in out


def test_hygiene_clean_file_passes(env, capsys):
    tmp_path, _, calls = env
    put(tmp_path / 'train.jsonl', [row('a'), row('b', 'general')])
    code, _ = cli(tmp_path, capsys, '--estimate-only', eval_rows=[row('e1', 'interaction_eval')])
    assert code == 0


def test_unknown_model_is_clear_error_before_tokenizer(env, capsys):
    tmp_path, _, calls = env
    code, out = cli(tmp_path, capsys, '--model', 'nope/Model', counter=None)
    assert code == 6 and 'nope/Model' in out and calls == []


def test_metrics_file_closed_on_crash():
    import inspect
    assert 'with (log_dir' in inspect.getsource(train_sft.run_training)


def test_chars_flag_prints_approximate(env, capsys):
    tmp_path, _, calls = env
    code, out = cli(tmp_path, capsys, '--estimate-only', '--chars-per-token-estimate', counter=None)
    assert code == 0
    assert 'approximate: True' in out


def test_defaults_match_recipe():
    a = train_sft.build_parser().parse_args([])
    assert (a.model, a.rank, a.lr, a.epochs, a.batch_size, a.max_length, a.seed, a.save_every) == \
        ('Qwen/Qwen3.6-35B-A3B', 32, 3e-4, 2, 32, 4096, 0, 40)


def test_modules_import_without_tinker(monkeypatch):
    monkeypatch.setitem(sys.modules, 'tinker', None)
    import importlib

    from app.synth.train import eval_sft
    importlib.reload(train_sft)
    importlib.reload(eval_sft)
    assert os.environ.get('TINKER_API_KEY') != 'x'


def test_eval_sft_score_rows():
    from app.synth.train import eval_sft
    ex = [{'tag': 'a', 'messages': [{'role': 'assistant', 'content': '{"action":"idle"}'}]},
          {'tag': 'a', 'messages': [{'role': 'assistant', 'content': '{"action":"idle"}'}]}]
    r = eval_sft.score_rows(ex, ['{"action":"idle"}', 'garbage'])
    assert (r['n'], r['parsed'], r['correct']) == (2, 1, 1)
    assert r['confusion']['idle'] == {'idle': 1, 'UNPARSEABLE': 1}


# --- final review I8: eval_sft prints an estimate, needs --yes over $1, records spend -----

def eval_file(path, n=3, chars=40):
    rows = [{'id': f'e{i}', 'kind': 'interaction_eval', 'tag': 't', 'messages': [
        {'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'x' * chars},
        {'role': 'assistant', 'content': '{"action": "idle"}'}]} for i in range(n)]
    put(path, rows)
    return path


def test_eval_sft_prints_the_estimate_first_and_records_the_spend(tmp_path, capsys):
    from app.synth import run_eval
    from app.synth.train import eval_sft
    ev = eval_file(tmp_path / 'sft_eval.jsonl')
    order = []

    def fake_sample(args, examples):
        order.append(capsys.readouterr().out)
        return ['{"action": "idle"}'] * len(examples)
    code = eval_sft.main(['--eval', str(ev), '--model_path', 'tinker://x'], sample_fn=fake_sample)
    assert code == 0 and 'estimated cost: $' in order[0] and 'estimated tokens' in order[0]
    want = run_eval.estimate([{'stream_text': 'x' * 40}] * 3, prompt_passes=1, completion_tokens=eval_sft.MAX_TOKENS)
    entries = json.loads(eval_sft.LEDGER_PATH.read_text())['entries']
    assert [e['label'] for e in entries] == ['tinker:eval-sft-sft_eval']
    assert entries[0]['cost_usd'] == pytest.approx(want['usd'])
    assert 'action accuracy 3/3' in capsys.readouterr().out


def test_eval_sft_refuses_over_one_dollar_without_yes(tmp_path):
    from app.synth.train import eval_sft
    ev = eval_file(tmp_path / 'big.jsonl', n=2, chars=6_000_000)
    called = []
    fake = lambda args, examples: called.append(1) or ['{"action": "idle"}'] * len(examples)  # noqa: E731
    with pytest.raises(SystemExit, match='--yes'):
        eval_sft.main(['--eval', str(ev), '--model_path', 'tinker://x'], sample_fn=fake)
    assert called == [] and not eval_sft.LEDGER_PATH.exists()
    assert eval_sft.main(['--eval', str(ev), '--model_path', 'tinker://x', '--yes'], sample_fn=fake) == 0
    assert called == [1] and json.loads(eval_sft.LEDGER_PATH.read_text())['entries'][0]['cost_usd'] > 1


# --- final review 19: run.json records the prompt version --------------------------------

def test_run_json_records_the_v3_prompt_version(env, capsys):
    tmp_path, _, _ = env
    assert cli(tmp_path, capsys)[0] == 0
    assert json.loads((tmp_path / 'runs' / 'run1' / 'run.json').read_text())['prompt_version'] == 'v3'


# --- final review T9: _train_loop with a fake client (no tinker import) ------------------

class _Future:
    def __init__(self, value=None): self.value = value
    def result(self): return self.value


class FakeClient:
    def __init__(self, crash_at=None, progress=None):
        self.lrs, self.batches, self.steps_seen, self.forwards = [], [], [], 0
        self.crash_at, self.progress = crash_at, progress

    def forward_backward(self, batch, loss_fn):
        self.steps_seen.append(self.progress.steps_done)
        if self.crash_at is not None and len(self.batches) + 1 == self.crash_at:
            raise RuntimeError('boom')
        self.batches.append([d.id for d in batch])
        return _Future(type('R', (), {'loss_fn_outputs': [{'logprobs': [0.0]} for _ in batch]})())

    def optim_step(self, params):
        self.lrs.append(params.learning_rate)
        return _Future()

    def forward(self, datums, loss_fn):
        self.forwards += 1
        return _Future(type('R', (), {'loss_fn_outputs': [{'logprobs': [0.0]} for _ in datums]})())


class FakeTinker:
    class AdamParams:
        def __init__(self, learning_rate, **kw): self.learning_rate = learning_rate


class FakeCheckpoints:
    def __init__(self): self.saved = []
    def save_checkpoint(self, **kw): self.saved.append((kw['name'], kw['loop_state']['batch']))


def drive_loop(tmp_path, monkeypatch, seed=0, epochs=3, n=12, batch_size=4, save_every=2, crash_at=None):
    import argparse
    import io
    from types import SimpleNamespace
    monkeypatch.setattr(train_sft, 'to_datums', lambda examples, renderer, max_length: [
        SimpleNamespace(id=ex['id'], loss_fn_inputs={'weights': [1.0]}) for ex in examples])
    monkeypatch.setattr(train_sft.time, 'time', lambda: 0.0)
    args = argparse.Namespace(seed=seed, epochs=epochs, batch_size=batch_size, save_every=save_every, lr=1e-3,
                              max_length=64)
    train = [{'id': f'x{i}', 'messages': []} for i in range(n)]
    n_batches = n // batch_size
    progress = train_sft.Progress()
    client = FakeClient(crash_at, progress)
    ckpt = FakeCheckpoints()
    try:
        step = train_sft._train_loop(args, client, None, train, [SimpleNamespace(loss_fn_inputs={'weights': [1.0]})], n_batches,
                                     n_batches * epochs, 0, io.StringIO(), progress, FakeTinker, ckpt,
                                     lambda logprobs, weights: 0.0, tmp_path)
    except RuntimeError:
        step = None
    return step, client, ckpt, progress


def test_train_loop_steps_lr_schedule_checkpoints_and_progress(tmp_path, monkeypatch):
    step, client, ckpt, progress = drive_loop(tmp_path, monkeypatch)
    total = 3 * 3
    assert step == total and len(client.lrs) == total and len(client.batches) == total
    assert client.lrs[0] == pytest.approx(1e-3) and client.lrs[1] == pytest.approx(1e-3 * (1 - 1 / total))
    assert client.lrs[-1] == pytest.approx(1e-3 * (1 - (total - 1) / total))
    assert ckpt.saved == [(f'step{s:05d}', s) for s in (2, 4, 6, 8)]
    assert client.steps_seen == list(range(total)) and progress.steps_done == total
    assert client.forwards == 3  # one eval forward per epoch


def test_train_loop_shuffles_each_epoch_with_random_seed(tmp_path, monkeypatch):
    import random
    _, a, _, _ = drive_loop(tmp_path, monkeypatch, seed=7)
    _, b, _, _ = drive_loop(tmp_path, monkeypatch, seed=7)
    _, c, _, _ = drive_loop(tmp_path, monkeypatch, seed=8)
    assert a.batches == b.batches and a.batches != c.batches
    rng, ids, want = random.Random(7), [f'x{i}' for i in range(12)], []
    for _ in range(3):
        rng.shuffle(ids)
        want += [ids[k:k + 4] for k in range(0, 12, 4)]
    assert a.batches == want


def test_a_crash_on_step_k_leaves_k_minus_one_steps_done(tmp_path, monkeypatch):
    step, client, _, progress = drive_loop(tmp_path, monkeypatch, crash_at=5)
    assert step is None and progress.steps_done == 4 and len(client.lrs) == 4


# --- v3: --init_from (mock service only; no training run) -----------------------------------

class _InitService:
    def __init__(self):
        self.calls = []

    def create_training_client_from_state(self, path):
        self.calls.append(('state', path))
        return _Future('state-client')

    def create_training_client_from_state_with_optimizer(self, path):
        self.calls.append(('resume', path))
        return _Future('resume-client')

    def create_lora_training_client(self, base_model, rank):
        self.calls.append(('lora', base_model))
        return _Future('lora-client')


def _args(**kw):
    import argparse
    return argparse.Namespace(**{'model': 'Qwen/Qwen3.6-35B-A3B', 'rank': 32, 'init_from': None, **kw})


def test_init_from_loads_the_state_with_a_fresh_optimizer():
    svc = _InitService()
    path = 'tinker://run:train:0/weights/final'
    assert train_sft.make_client(svc, _args(init_from=path), None) == ('state-client', 0)
    assert svc.calls == [('state', path)]


def test_own_checkpoint_resumes_before_init_from():
    import types
    svc = _InitService()
    resume = types.SimpleNamespace(batch=7, state_path='tinker://mine/weights/step00007')
    assert train_sft.make_client(svc, _args(init_from='tinker://run/weights/final'), resume) == ('resume-client', 7)
    assert svc.calls == [('resume', 'tinker://mine/weights/step00007')]


def test_no_init_from_is_a_fresh_lora():
    svc = _InitService()
    assert train_sft.make_client(svc, _args(), None) == ('lora-client', 0)


def test_sampler_path_is_refused_before_any_work(capsys):
    code = train_sft.main(['--init_from', 'tinker://run:train:0/sampler_weights/final', '--estimate-only'])
    assert code == 7 and 'sampler_weights' in capsys.readouterr().err
    assert train_sft.check_init_from('tinker://run/weights/final') is None
    assert train_sft.check_init_from('/local/weights/final')
