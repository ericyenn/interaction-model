import json

import pytest

from app.synth import run_eval


def eval_rows(n=3):
    return [{'point_id': f's:{i}', 'session_id': 's', 'stream_text': f'T{i}',
             'gold': {'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'} if i == 0
             else {'action': 'idle'},
             'condition': {'moment': 'just_typed', 'doc_len_bucket': '<30', 'entity_kind': 'none',
                           'instruction_position': 'unknown', 'session_kind': 'real'},
             'contract_fingerprint': 'f'} for i in range(n)]


def write_eval(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


class FakeTransport:
    def __init__(self):
        self.calls = []

    async def prepare(self):
        self.calls.append('prepare')

    def prefix(self, stream_text):
        return [stream_text]

    async def score_names(self, prefix):
        import math
        winner = 'mark' if prefix == ['T0'] else 'idle'
        return [math.log(.9) if n == winner else math.log(.02) for n in run_eval.ACTIONS]

    async def complete(self, prefix, name):
        self.calls.append(('complete', name))
        return '{"action": "mark", "kind": "filler", "span": "um", "style": "highlight"}'


def test_list_makes_no_call_and_prints_count_and_cost(tmp_path, capsys, monkeypatch):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    monkeypatch.setattr(run_eval, 'make_transport', lambda *a, **k: pytest.fail('no transport in --list'))
    code = run_eval.main(['--eval', str(ev), '--sampler', 'tinker://x', '--out', str(tmp_path / 'o.json'), '--list',
                          '--prompt-version', 'v2'])
    out = capsys.readouterr().out
    assert code == 0
    assert 'points: 3' in out and 'estimated cost: $' in out and 'estimated tokens' in out
    assert not (tmp_path / 'o.json').exists()


def test_run_with_fake_transport_scores_and_writes(tmp_path, capsys):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    out = tmp_path / 'o.json'
    t = FakeTransport()
    code = run_eval.main(['--eval', str(ev), '--sampler', 'tinker://x', '--out', str(out), '--prompt-version', 'v2'],
                         transport_factory=lambda sampler, b=None: t)
    assert code == 0
    data = json.loads(out.read_text())
    assert [p['action']['action'] for p in data['predictions']] == ['mark', 'idle', 'idle']
    assert data['scores']['overall']['mark_recall'] == {'n': 1, 'value': 1.0}
    assert data['scores']['overall']['idle_correctness'] == {'n': 2, 'value': 1.0}
    assert t.calls.count(('complete', 'mark')) == 1 and all(c != ('complete', 'idle') for c in t.calls)
    assert 'estimated cost' in capsys.readouterr().out


def test_max_points(tmp_path):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows(3))
    out = tmp_path / 'o.json'
    run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(out), '--max-points', '2', '--prompt-version', 'v2'],
                  transport_factory=lambda s, b=None: FakeTransport())
    assert len(json.loads(out.read_text())['predictions']) == 2


def test_refuses_over_one_dollar_without_yes(tmp_path):
    big = eval_rows(1)
    big[0]['stream_text'] = 'x' * 40_000_000
    ev = write_eval(tmp_path / 'e.jsonl', big)
    t = FakeTransport()
    with pytest.raises(SystemExit):
        run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v2'],
                      transport_factory=lambda s, b=None: t)
    assert t.calls == []


def test_unparseable_completion_is_none(tmp_path):
    class Bad(FakeTransport):
        async def complete(self, prefix, name):
            return 'garbage'
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows(1))
    out = tmp_path / 'o.json'
    run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(out), '--prompt-version', 'v2'],
                  transport_factory=lambda s, b=None: Bad())
    assert json.loads(out.read_text())['predictions'][0]['action'] is None


def run_main(tmp_path, rows, factory, *extra):
    ev = write_eval(tmp_path / 'e.jsonl', rows)
    out = tmp_path / 'o.json'
    version = [] if '--prompt-version' in extra else ['--prompt-version', 'v2']  # required (final review 14)
    code = run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(out), *version, *extra],
                         transport_factory=factory)
    return code, json.loads(out.read_text())


def test_predict_paths():
    import asyncio
    import math

    class T(FakeTransport):
        def __init__(self, scores=None, completion=None, exc=None):
            super().__init__()
            self.s, self.c, self.exc = scores, completion, exc

        def prefix(self, text):
            if self.exc:
                raise self.exc
            return [text]

        async def score_names(self, prefix):
            return self.s

        async def complete(self, prefix, name):
            return self.c
    good = [math.log(.9)] + [math.log(.02)] * 5  # idle wins
    assert asyncio.run(run_eval.predict(T(good), 'x')) == {'action': 'idle'}
    with pytest.raises(ValueError):  # invalid scores fail the point, as in the app
        asyncio.run(run_eval.predict(T([0.5] * 6), 'x'))
    mark_wins = [math.log(.02), math.log(.9)] + [math.log(.02)] * 4
    assert asyncio.run(run_eval.predict(T(mark_wins, '{"action": "idle"}'), 'x')) is None  # name mismatch
    with pytest.raises(run_eval.PromptTooLong):
        asyncio.run(run_eval.predict(T(exc=run_eval.PromptTooLong(5000)), 'x'))


class Flaky(FakeTransport):
    def __init__(self, fail_ids=(), exc=RuntimeError('boom')):
        super().__init__()
        self.fail, self.exc = set(fail_ids), exc

    def prefix(self, text):
        if text in self.fail:
            raise self.exc
        return [text]


def test_failed_counted_and_exit_nonzero(tmp_path):
    rows = eval_rows(10)
    code, data = run_main(tmp_path, rows, lambda s, b=None: Flaky({'T7'}))  # 1 of 10 = 10% > 5%
    assert code == 1
    assert data['failed']['count'] == 1 and data['failed']['reasons']['RuntimeError']['count'] == 1
    assert data['predictions'][7]['action'] is None
    assert data['scores']['n'] == 10


def test_few_failures_exit_zero(tmp_path):
    code, data = run_main(tmp_path, eval_rows(30), lambda s, b=None: Flaky({'T7'}))  # 3.3%
    assert code == 0 and data['failed']['count'] == 1


def test_abort_early_when_first_five_fail_same_class(tmp_path):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows(8))
    t = Flaky({f'T{i}' for i in range(8)}, ValueError('Tinker billing is blocked'))
    with pytest.raises(SystemExit, match='first 5'):
        run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v2'],
                      transport_factory=lambda s, b=None: t)
    assert not (tmp_path / 'o.json').exists()


def test_too_long_excluded_from_denominators_and_not_failed(tmp_path):
    rows = eval_rows(3)  # gold: mark, idle, idle
    code, data = run_main(tmp_path, rows, lambda s, b=None: Flaky({'T1'}, run_eval.PromptTooLong(4000)))
    assert code == 0
    assert data['too_long'] == {'count': 1, 'point_ids': ['s:1']}
    assert data['failed']['count'] == 0
    assert data['scores']['n'] == 2
    assert data['scores']['overall']['idle_correctness'] == {'n': 1, 'value': 1.0}
    assert [p['point_id'] for p in data['predictions']] == ['s:0', 's:2']


def test_budget_scales_with_estimate_and_yes():
    assert run_eval.budget_usd(0.2, False) == pytest.approx(0.3)
    assert run_eval.budget_usd(100, False) == 5.0
    assert run_eval.budget_usd(2, True) == 6.0
    assert run_eval.budget_usd(100, True) == 25.0


def test_budget_passed_to_factory(tmp_path):
    seen = []
    run_main(tmp_path, eval_rows(2), lambda s, b=None: seen.append(b) or FakeTransport())
    assert len(seen) == 1 and 0 < seen[0] <= 5.0


def test_sampler_default_read_after_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv('TINKER_SAMPLER_PATH', raising=False)
    monkeypatch.setattr(run_eval, 'ROOT', tmp_path)
    (tmp_path / '.env').write_text('TINKER_SAMPLER_PATH=tinker://from-dotenv\n')
    seen = []
    monkeypatch.setattr(run_eval, 'make_transport', lambda s, b=None: seen.append(s) or FakeTransport())
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows(1))
    run_eval.main(['--eval', str(ev), '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v2'])
    monkeypatch.delenv('TINKER_SAMPLER_PATH', raising=False)
    assert seen == ['tinker://from-dotenv']


def test_make_transport_starts_each_run_on_a_clean_ledger(tmp_path, monkeypatch):
    from decimal import Decimal
    monkeypatch.setattr(run_eval, 'ROOT', tmp_path)
    monkeypatch.delenv('TINKER_SAMPLER_PATH', raising=False)
    first = run_eval.make_transport('tinker://a', 1.0)
    first.store.reserve('r1', Decimal('0.4'))
    assert first.store.usage()['committed_usd'] > 0
    second = run_eval.make_transport('tinker://b', 1.0)
    assert second.store.usage()['committed_usd'] == 0
    monkeypatch.delenv('TINKER_SAMPLER_PATH', raising=False)


def test_exit_code_denominator_excludes_too_long(tmp_path):
    # 20 points, 10 too long, 1 failed: 1/10 = 10% > 5% -> exit 1 (1/20 would not exceed 5%)
    rows = eval_rows(20)
    long_ids = {f'T{i}' for i in range(1, 11)}

    class T(Flaky):
        def prefix(self, text):
            if text in long_ids:
                raise run_eval.PromptTooLong(4000)
            return super().prefix(text)
    code, data = run_main(tmp_path, rows, lambda s, b=None: T({'T15'}))
    assert data['too_long']['count'] == 10 and data['failed']['count'] == 1
    assert code == 1


class RecordingTransport(FakeTransport):
    """prefix() records the system prompt the app's renderer would send for this transport's version."""
    def __init__(self):
        super().__init__()
        self.prompt_version = 'unset'
        self.systems = []

    def prefix(self, stream_text):
        from app.schema import build_messages
        self.systems.append(build_messages(stream_text, self.prompt_version)[0]['content'])
        return [stream_text]


@pytest.mark.parametrize('flag, expected', [(['--prompt-version', 'v1'], 'v1'), (['--prompt-version', 'v2'], 'v2')])
def test_prompt_version_selects_the_system_prompt(tmp_path, flag, expected):
    from app import model_schema, schema
    t = RecordingTransport()
    code, data = run_main(tmp_path, eval_rows(2), lambda s, b=None: t, *flag)
    assert code == 0 and t.prompt_version == expected and data['prompt_version'] == expected
    want = model_schema.SYSTEM_PROMPT if expected == 'v1' else schema.SYSTEM_PROMPT_V2
    assert t.systems and all(sp == want for sp in t.systems)


def test_list_prints_prompt_version(tmp_path, capsys):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    run_eval.main(['--eval', str(ev), '--out', str(tmp_path / 'o.json'), '--list', '--prompt-version', 'v2'])
    assert 'prompt version: v2' in capsys.readouterr().out
    run_eval.main(['--eval', str(ev), '--out', str(tmp_path / 'o.json'), '--list', '--prompt-version', 'v1'])
    assert 'prompt version: v1' in capsys.readouterr().out


def test_unknown_prompt_version_rejected(tmp_path):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    with pytest.raises(SystemExit):
        run_eval.main(['--eval', str(ev), '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v9', '--list'])


def test_v2_run_scores_multi_span_prediction_against_multi_span_gold(tmp_path):
    rows = eval_rows(1)
    rows[0]['gold'] = {'action': 'mark', 'kind': 'filler', 'spans': ['um', 'uh'], 'style': 'highlight'}

    class Two(FakeTransport):
        async def complete(self, prefix, name):
            return '{"action": "mark", "kind": "filler", "spans": ["uh", "um"], "style": "highlight"}'
    _, data = run_main(tmp_path, rows, lambda s, b=None: Two())
    assert data['scores']['overall']['mark_exact'] == {'n': 1, 'value': 1.0}


# --- final review: v1 comparison (I3) and the synthetic eval rows (I4) -------------------

V2_STREAM = ('<stream_event index=0 t+0ms source=user state=active revised=false>\nunderline um and uh. um uh\n'
             '</stream_event>\n'
             '<assistant_action after=0>{"action": "mark", "kind": "filler", "spans": ["um", "uh"], "style": "highlight"}'
             '</assistant_action>\n'
             '<stream_event index=1 t+900ms source=user state=paused revised=false>\n\n</stream_event>\n'
             '<assistant_action after=1>{"action": "respond", "text": "ok"}</assistant_action>\n'
             '<current_text>\nunderline um and uh. um uh\n<assistant_action after=1>{"action": "mark", "kind": "x", '
             '"spans": ["a", "b"], "style": "highlight"}</assistant_action>\n</current_text>\n'
             '<PREDICT_THIS_ACTION>')
V1_STREAM = ('<stream_event index=0 t+0ms source=user state=active revised=false>\nunderline um and uh. um uh\n'
             '</stream_event>\n'
             '<assistant_action after=0>{"action": "mark", "kind": "filler", "span": "um", "style": "highlight"}'
             '</assistant_action>\n'
             '<assistant_action after=0>{"action": "mark", "kind": "filler", "span": "uh", "style": "highlight"}'
             '</assistant_action>\n'
             '<stream_event index=1 t+900ms source=user state=paused revised=false>\n\n</stream_event>\n'
             '<assistant_action after=1>{"action": "respond", "text": "ok"}</assistant_action>\n'
             '<current_text>\nunderline um and uh. um uh\n<assistant_action after=1>{"action": "mark", "kind": "x", '
             '"spans": ["a", "b"], "style": "highlight"}</assistant_action>\n</current_text>\n'
             '<PREDICT_THIS_ACTION>')


def test_v1_rerender_of_prior_mark_lines_exact_bytes():
    from app.model_schema import PREDICT_MARKER
    assert PREDICT_MARKER == '<PREDICT_THIS_ACTION>'
    assert run_eval.v1_stream(V2_STREAM) == V1_STREAM
    assert run_eval.v1_stream(V1_STREAM) == V1_STREAM  # already v1: unchanged


def test_v1_run_scores_v1_streams_and_excludes_followups(tmp_path, capsys):
    rows = eval_rows(3)
    rows[1]['stream_text'] = V2_STREAM
    rows[2]['condition'] = {**rows[2]['condition'], 'moment': 'followup'}
    seen = []

    class T(FakeTransport):
        def prefix(self, stream_text):
            seen.append(stream_text)
            return [stream_text]
    code, data = run_main(tmp_path, rows, lambda s, b=None: T(), '--prompt-version', 'v1')
    assert code == 0 and seen == ['T0', V1_STREAM]
    assert data['excluded_followups'] == {'count': 1, 'point_ids': ['s:2']}
    assert data['scores']['n'] == 2 and 'excluded follow-up points: 1' in capsys.readouterr().out
    code, data = run_main(tmp_path, rows, lambda s, b=None: T(), '--prompt-version', 'v2')
    assert data['scores']['n'] == 3 and data['excluded_followups']['count'] == 0 and seen[-1] == rows[2]['stream_text']


def test_list_works_on_the_synthetic_eval_rows_from_build_sft(tmp_path, capsys):
    from tests.test_synth_build import pt, varied, write, fake_general
    from app.synth.build import build_sft
    rows = varied(4, 4)
    for r in rows:
        r['trigger'] = 'followup' if r['index'] == 1 else 'chunk'
    tags = {r['session_id']: {'category': 'cat', 'split': 'eval' if r['session_id'] == 'sm1' else 'train', 'noise': {}}
            for r in rows}
    (tmp_path / 'tags.json').write_text(json.dumps(tags))
    build_sft(write(tmp_path / 'p.jsonl', rows), None, tmp_path / 't.jsonl', tmp_path / 'e.jsonl',
              general_loader=fake_general, tags_path=tmp_path / 'tags.json', out_eval_rows=tmp_path / 'er.jsonl')
    er = [json.loads(l) for l in (tmp_path / 'er.jsonl').read_text().splitlines()]
    assert er and {r['session_id'] for r in er} == {'sm1'}
    for r in er:
        assert set(r) == {'point_id', 'session_id', 'stream_text', 'gold', 'condition', 'contract_fingerprint',
                          'rules_hash'}
        assert r['condition']['session_kind'] == 'synthetic' and r['condition']['instruction_position'] == 'unknown'
        assert list(r['gold']) == ['action', 'kind', 'spans', 'style']
    capsys.readouterr()
    code = run_eval.main(['--eval', str(tmp_path / 'er.jsonl'), '--out', str(tmp_path / 'o.json'), '--list',
                          '--prompt-version', 'v2'])
    assert code == 0 and f'points: {len(er)}' in capsys.readouterr().out


# --- final review: --prompt-version required (14), estimated spend recorded (I8) ----------

@pytest.mark.parametrize('extra', [[], ['--list']])
def test_prompt_version_is_required(tmp_path, extra):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    t = FakeTransport()
    with pytest.raises(SystemExit) as info:
        run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(tmp_path / 'o.json'), *extra],
                      transport_factory=lambda s, b=None: t)
    assert info.value.code == 2 and t.calls == []


def test_a_run_records_its_estimated_spend_under_a_tinker_eval_label(tmp_path):
    from app.synth.spend import SpendLedger
    from app.synth.train import train_sft
    rows = eval_rows(3)
    code, data = run_main(tmp_path, rows, lambda s, b=None: FakeTransport())
    entries = json.loads(run_eval.LEDGER_PATH.read_text())['entries']
    assert [e['label'] for e in entries] == ['tinker:eval-e']
    assert entries[0]['cost_usd'] == pytest.approx(data['estimate']['usd']) and entries[0]['cost_usd'] > 0
    assert SpendLedger(run_eval.LEDGER_PATH, train_sft.TINKER_CAP_USD).spent_with_prefix('tinker:') == \
        pytest.approx(data['estimate']['usd'])  # train_sft's cap counts eval spend


def test_list_and_a_refused_run_record_no_spend(tmp_path):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows())
    run_eval.main(['--eval', str(ev), '--out', str(tmp_path / 'o.json'), '--list', '--prompt-version', 'v2'])
    big = eval_rows(1)
    big[0]['stream_text'] = 'x' * 40_000_000
    with pytest.raises(SystemExit):
        run_main(tmp_path, big, lambda s, b=None: FakeTransport())
    assert not run_eval.LEDGER_PATH.exists()


def test_estimate_with_one_prompt_pass_and_a_longer_completion():
    rows = [{'stream_text': 'x' * 400}]
    two = run_eval.estimate(rows)
    one = run_eval.estimate(rows, prompt_passes=1, completion_tokens=256)
    prompt = 100 + run_eval.PROMPT_OVERHEAD_TOKENS
    assert two['tokens'] == 2 * prompt + run_eval.COMPLETION_TOKENS
    assert one['tokens'] == prompt + 256
    assert one['usd'] == pytest.approx((prompt * 0.45 + 256 * 1.335) / 1e6)


# --- v3 ---------------------------------------------------------------------------------------

def test_v3_predict_ignores_backchannel_and_parses_v3_shapes():
    import asyncio
    import math

    class T(FakeTransport):
        def __init__(self, scores, completion):
            super().__init__()
            self.s, self.c = scores, completion

        async def score_names(self, prefix):
            return self.s

        async def complete(self, prefix, name):
            self.calls.append(('complete', name))
            return self.c
    # ACTIONS order: idle, mark, delegate, skip, respond, backchannel. backchannel (not a v3 name) is highest, respond next.
    s = [math.log(.01), math.log(.01), math.log(.01), math.log(.02), math.log(.3), math.log(.6)]
    t = T(s, '{"action": "respond", "source": "lookup_0", "text": "yep"}')
    assert asyncio.run(run_eval.predict(t, 'x', 'v3')) == {'action': 'respond', 'source': 'lookup_0', 'text': 'yep'}
    assert t.calls[-1] == ('complete', 'respond')
    assert asyncio.run(run_eval.predict(T(s, '{"action": "respond", "text": "hi"}'), 'x', 'v3')) is None


def test_v3_scores_source_and_hold():
    from app.synth.score import score
    d = '<assistant_action after=0>{"action": "delegate", "task": "abbey road year", "id": "lookup_0"}</assistant_action>\n'
    t = '<stream_event index=1 t+5ms source=tool state=active revised=false tool_id=lookup_0>\n1969\n</stream_event>\n'
    hold_stream = ('<stream_event index=0 t+0ms source=user state=active revised=false>\nabbey road year?\n</stream_event>\n'
                   + d + t + '<current_text>\nabbey road year?\n</current_text>\n<PREDICT_THIS_ACTION>')
    rows = [{'point_id': 'a', 'stream_text': hold_stream, 'gold': {'action': 'idle'}},
            {'point_id': 'b', 'stream_text': 'x', 'gold': {'action': 'respond', 'source': 'lookup_0'}},
            {'point_id': 'c', 'stream_text': 'x', 'gold': {'action': 'skip', 'source': 'lookup_1', 'reason': 'r'}}]
    preds = [{'point_id': 'a', 'action': {'action': 'respond', 'source': 'lookup_0'}},
             {'point_id': 'b', 'action': {'action': 'respond', 'source': 'lookup_0'}},
             {'point_id': 'c', 'action': {'action': 'skip', 'source': 'lookup_0', 'reason': 'r'}}]
    o = score(rows, preds)['overall']
    assert o['source_accuracy'] == {'n': 2, 'value': 0.5}
    assert o['hold_correctness'] == {'n': 1, 'value': 0.0} and o['premature_respond']['value'] == 1.0
    assert o['accuracy']['respond'] == {'n': 1, 'value': 1.0}


class Slow(FakeTransport):
    """Records how many predictions are in flight at once; later rows finish first."""
    def __init__(self):
        super().__init__()
        self.live = self.peak = 0

    async def score_names(self, prefix):
        import asyncio
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0.01 if prefix == ['T1'] else 0)
        self.live -= 1
        return await super().score_names(prefix)


def test_concurrency_runs_points_in_parallel_and_keeps_row_order(tmp_path):
    t = Slow()
    code, data = run_main(tmp_path, eval_rows(20), lambda s, b=None: t, '--concurrency', '8')
    assert code == 0
    assert [p['point_id'] for p in data['predictions']] == [f's:{i}' for i in range(20)]
    assert data['predictions'][0]['action']['action'] == 'mark'
    assert 1 < t.peak <= 8


def test_concurrency_one_is_sequential(tmp_path):
    t = Slow()
    run_main(tmp_path, eval_rows(6), lambda s, b=None: t, '--concurrency', '1')
    assert t.peak == 1


def test_abort_still_fires_with_concurrency(tmp_path):
    ev = write_eval(tmp_path / 'e.jsonl', eval_rows(30))
    t = Flaky({f'T{i}' for i in range(30)}, ValueError('Tinker billing is blocked'))
    with pytest.raises(SystemExit, match='first 5'):
        run_eval.main(['--eval', str(ev), '--sampler', 's', '--out', str(tmp_path / 'o.json'), '--prompt-version', 'v2',
                       '--concurrency', '16'], transport_factory=lambda s, b=None: t)
