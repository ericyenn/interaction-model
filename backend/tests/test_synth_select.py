import json
import random

import pytest

from app.synth.batch_labeler import AskRates, RoundState, drive, expected_asked, export_round, rate_scale, select_point
from app.synth.build import generate
from app.synth.points import PendingPoint, SessionRun
from app.synth.scenarios import Scenario, scenario_to_json

from test_synth_batch import burst, hook_with, read, write_labels

IDLE = {'action': 'idle'}


def pp(index, trigger='chunk', sid='s'):
    return PendingPoint(sid, index, 0.0, trigger, index, 'x')


def long_keys(words=60):
    text = ''.join(f'word{i} ' for i in range(words))
    return burst(text, 0.0, step=0.12)


def test_select_is_deterministic_and_independent_of_other_inputs():
    r = AskRates()
    a = [select_point(pp(i), 0, 7, r) for i in range(200)]
    assert a == [select_point(pp(i), 0, 7, r) for i in range(200)]
    assert a != [select_point(pp(i), 0, 8, r) for i in range(200)]


def test_empirical_rates_within_three_points():
    r = AskRates(first_n=0, cap=10 ** 9)
    for trig, want in (('pause', 0.6), ('revision', 0.2), ('chunk', 0.08)):
        got = sum(select_point(pp(i, trig, f'id{i % 50}'), 0, 1, r) for i in range(10_000)) / 10_000
        assert abs(got - want) < 0.03, (trig, got)


def test_first_n_tool_always_restart_followup_by_rate_and_cap_enforced():
    r = AskRates(chunk=0.0, pause=0.0, revision=0.0)
    assert all(select_point(pp(i, 'chunk'), 0, 3, r) for i in range(2))
    assert not any(select_point(pp(i, 'chunk'), 0, 3, r) for i in range(2, 300))
    assert all(select_point(pp(i, 'tool'), 0, 3, r) for i in range(5, 300))
    assert all(select_point(pp(i, 'followup'), 0, 3, r) for i in range(5, 300))
    full = AskRates(chunk=1.0, pause=1.0, revision=1.0, cap=24)
    assert select_point(pp(50, 'chunk'), 23, 3, full)
    assert not select_point(pp(50, 'chunk'), 24, 3, full)
    assert select_point(pp(50, 'tool'), 99, 3, full)  # tools ignore the cap
    assert select_point(pp(50, 'followup'), 99, 3, full)  # so do follow-ups


def test_defaults_restart_is_a_rate_and_followup_always():
    r = AskRates()
    assert r.restart == 0.3 and r.followup == 1.0
    got = sum(select_point(pp(i, 'restart', f'id{i % 50}'), 0, 1, AskRates(first_n=0, cap=10 ** 9))
              for i in range(10_000)) / 10_000
    assert abs(got - 0.3) < 0.03
    assert all(select_point(pp(i, 'followup', f'id{i}'), 24, 1, AskRates(first_n=0, restart=0.0)) for i in range(100))


def test_followups_do_not_count_toward_expected_asked_or_the_scale():
    r = AskRates(first_n=0, pause=0.5, revision=0.5, chunk=0.5, cap=3)
    base = [pp(i, 'pause') for i in range(10)]
    with_follow = base + [pp(i, 'followup') for i in range(10, 20)]
    assert expected_asked(with_follow, r, 1.0) == expected_asked(base, r, 1.0)
    assert rate_scale(with_follow, r) == rate_scale(base, r)


def test_everything_asks_all():
    r = AskRates.everything()
    assert all(select_point(pp(i, 'chunk'), 999, 0, r) for i in range(100))


def make(n=2, words=60):
    return {f's{i}': SessionRun(f's{i}', long_keys(words), random.Random(i)) for i in range(n)}


def test_export_skips_unselected_and_answers_idle_without_action_lines(tmp_path):
    runs = make(1)
    state = RoundState(seed=1, rates=AskRates(first_n=0, chunk=0.0, pause=0.0, revision=0.0))
    assert export_round(runs, tmp_path / 'r.jsonl', state=state) == 1  # only the always-asked last point
    run = runs['s0']
    assert len(run.points) > 5
    assert all(p.action == IDLE for p in run.points)
    assert len(state.unselected) == len(run.points)
    assert state.pending['s0'].index == len(run.points)
    assert set(state.unselected[0]) == {'session_id', 'index', 'trigger'}
    assert all('<assistant_action>' not in p.stream_text for p in run.points)


def test_session_reaches_next_selected_point_in_same_round(tmp_path):
    runs = make(1)
    state = RoundState(seed=1, rates=AskRates(first_n=0, chunk=0.3, pause=0.3, revision=0.3))
    n = export_round(runs, tmp_path / 'r.jsonl', state=state)
    assert n == 1
    row = read(tmp_path / 'r.jsonl')[0]
    pend = state.pending['s0']
    assert pend.point_id == row['point_id']
    assert pend.index == len(runs['s0'].points)  # earlier points were answered idle in the loop
    assert pend.index == len(state.unselected)


def test_hundred_point_session_asked_at_most_cap_plus_tools_and_rounds_equal_max_asked(tmp_path):
    runs = make(3, words=200)
    asked = {}

    def decide(row, i):
        asked[row['point_id']] = asked.get(row['point_id'], 0) + 1
        return IDLE

    res = drive(runs, tmp_path / 'w', hook_with(decide, tmp_path), ask_rates=AskRates(), seed=5)
    per = {sid: len(r.points) for sid, r in runs.items()}
    assert min(per.values()) > 50
    unsel = {}
    for u in res['unselected']:
        unsel[u['session_id']] = unsel.get(u['session_id'], 0) + 1
    n_asked = {sid: per[sid] - unsel.get(sid, 0) for sid in runs}
    assert max(n_asked.values()) <= 24  # no tool points here
    assert res['rounds'] == max(n_asked.values())
    assert len(res['unselected']) == sum(per.values()) - sum(n_asked.values()) > 0


def test_drive_default_none_asks_everything(tmp_path):
    runs = make(1, words=20)
    res = drive(runs, tmp_path / 'w', hook_with(lambda r, i: IDLE, tmp_path))
    assert res['unselected'] == [] and res['rounds'] == len(runs['s0'].points)


def scen(sid, text, cat='idle_plain_prose'):
    return Scenario(id=sid, category=cat, text=text, instruction=None, instruction_position='middle',
                    split='train', noise={})


def test_generate_writes_only_asked_points_and_reports_counts(tmp_path):
    text = ' '.join(f'word{i}' for i in range(120)) + ' end '
    sp = tmp_path / 'sc.jsonl'
    sp.write_text(''.join(scenario_to_json(scen(f's{i}', text)) + '\n' for i in range(2)))
    seen = []

    def hook(round_file):
        rows = read(round_file)
        seen.extend(rows)
        return write_labels(tmp_path / (round_file.name + '.labels'),
                            [{'point_id': r['point_id'], 'action': IDLE} for r in rows])

    out = tmp_path / 'o'
    p = generate(True, 3, out, sp, hook, work_dir=tmp_path / 'w', token_counter=lambda s: len(s) // 4)
    pts = read(p)
    rep = json.loads((out / 'report.json').read_text())
    assert len(pts) == len(seen) == rep['asked']
    assert rep['unselected'] > 0 and rep['n_points'] == len(pts)
    assert rep['by_category']['idle_plain_prose']['asked'] == len(pts)
    assert rep['by_category']['idle_plain_prose']['unselected'] == rep['unselected']
    assert all(r['stream_text'] for r in pts) and len({r['point_id'] for r in pts}) == len(pts)

    out2 = tmp_path / 'o2'
    seen.clear()
    generate(True, 3, out2, sp, hook, work_dir=tmp_path / 'w2', token_counter=lambda s: len(s) // 4,
             ask_rates=AskRates.everything())
    rep2 = json.loads((out2 / 'report.json').read_text())
    assert rep2['unselected'] == 0 and rep2['asked'] == len(read(out2 / 'points.jsonl')) > len(pts)


# ---------- fix round 1 ----------

from app.synth.build import main as build_main  # noqa: E402
from app.synth.evalset import build_eval  # noqa: E402
from app.synth.points import ToolScript  # noqa: E402


def idle_hook(tmp_path, seen=None):
    tmp_path.mkdir(parents=True, exist_ok=True)

    def hook(round_file):
        rows = read(round_file)
        if seen is not None:
            seen.extend(rows)
        return write_labels(tmp_path / (round_file.name + '.labels'),
                            [{'point_id': r['point_id'], 'action': IDLE} for r in rows])
    return hook


def test_build_eval_asks_everything_by_default_and_honours_rates(tmp_path, trace_small):
    seen = []
    n_all = build_eval([trace_small], tmp_path / 'w1', idle_hook(tmp_path, seen), tmp_path / 'e1.jsonl')
    assert n_all == len(seen) > 3
    seen2 = []
    rates = AskRates(first_n=1, pause=0.0, revision=0.0, chunk=0.0)
    n = build_eval([trace_small], tmp_path / 'w2', idle_hook(tmp_path / 'x', seen2), tmp_path / 'e2.jsonl',
                   ask_rates=rates, seed=4)
    assert n == len(seen2) < n_all  # unselected points are not eval rows


def test_last_point_always_asked_even_when_cap_and_rates_would_skip_it(tmp_path):
    runs = make(1, words=120)
    seen = []
    rates = AskRates(first_n=0, pause=0.0, revision=0.0, chunk=0.0, cap=0)
    res = drive(runs, tmp_path / 'w', idle_hook(tmp_path, seen), ask_rates=rates, seed=2)
    last = len(runs['s0'].points) - 1
    assert last > 5 and last not in {u['index'] for u in res['unselected']}
    assert len(seen) == 1 and res['rounds'] == 1
    assert runs['s0'].points[last].trigger  # asked, answered


def test_pending_point_is_last_flag():
    run = SessionRun('s', long_keys(10), random.Random(0))
    flags = []
    while (p := run.next_point()) is not None:
        flags.append(p.is_last)
        run.answer(IDLE)
    assert flags[-1] is True and not any(flags[:-1])


def test_asks_spread_across_long_document_and_expected_within_cap(tmp_path):
    rates = AskRates(first_n=0, pause=0.5, revision=0.5, chunk=0.5, cap=20)
    runs = make(1, words=250)
    dry = SessionRun('s0', long_keys(250), random.Random(0)).dry_points()
    assert len(dry) > 60
    seen = []
    res = drive(runs, tmp_path / 'w', idle_hook(tmp_path, seen), ask_rates=rates, seed=9)
    n = len(runs['s0'].points)
    assert n == len(dry)  # the dry run matches the real run
    unsel = {u['index'] for u in res['unselected']}
    asked = [i for i in range(n) if i not in unsel]
    assert len(asked) <= rates.cap + 1  # cap backstop plus the always-asked last point
    for q in range(4):
        assert any(q * n // 4 <= i < (q + 1) * n // 4 for i in asked), (q, asked)
    assert expected_asked(dry, rates, rate_scale(dry, rates)) <= rates.cap + 1e-6


def test_selection_does_not_change_any_stream_text(tmp_path):
    a, b = make(2, words=80), make(2, words=80)
    drive(a, tmp_path / 'wa', idle_hook(tmp_path / 'a'), ask_rates=AskRates(), seed=3)
    drive(b, tmp_path / 'wb', idle_hook(tmp_path / 'b'))
    for sid in a:
        assert [p.stream_text for p in a[sid].points] == [p.stream_text for p in b[sid].points]
        assert [p.t for p in a[sid].points] == [p.t for p in b[sid].points]


def test_delegate_at_asked_point_yields_asked_tool_point(tmp_path):
    tools = [ToolScript('capital', 'Cairo is the capital.', delay_s=1.0)]
    text = 'what is the capital of Egypt right now '
    runs = {'s': SessionRun('s', burst(text, 0.0) + [(40.0, text + 'and more words ')], random.Random(0), tools)}
    streams = []
    n = {'i': 0}

    def hook(round_file):
        rows = read(round_file)
        streams.extend(r['stream_text'] for r in rows)
        n['i'] += 1
        act = ({'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'capital of Egypt'}}
               if n['i'] == 1 else IDLE)
        return write_labels(tmp_path / f'l{n["i"]}.jsonl', [{'point_id': r['point_id'], 'action': act} for r in rows])

    rates = AskRates(first_n=1, pause=0.0, revision=0.0, chunk=0.0)
    res = drive(runs, tmp_path / 'w', hook, ask_rates=rates, seed=1)
    assert any('source=tool' in s for s in streams)
    assert not any(u['trigger'] == 'tool' for u in res['unselected'])


def test_state_json_records_unselected(tmp_path):
    runs = make(1, words=80)
    res = drive(runs, tmp_path / 'w', idle_hook(tmp_path), ask_rates=AskRates(), seed=3)
    saved = json.loads((tmp_path / 'w' / 'state.json').read_text())
    assert saved['unselected'] == res['unselected'] and saved['unselected']


def test_cli_unknown_ask_rates_key_is_a_friendly_error(tmp_path, capsys):
    argv = ['generate', '--scenarios', str(tmp_path / 's.jsonl'), '--out-dir', str(tmp_path / 'o')]
    with pytest.raises(SystemExit) as e:
        build_main(argv + ['--ask-rates', '{"chunks": 0.5}'])
    assert e.value.code != 0 and 'chunks' in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        build_main(argv + ['--ask-rates', 'not json'])
    assert e.value.code != 0


def test_followup_points_are_asked_under_default_rates_and_do_not_count_toward_the_cap(tmp_path):
    mark = {'action': 'mark', 'kind': 'word', 'spans': ['word0'], 'style': 'highlight'}
    runs = {'s': SessionRun('s', [(0.5, 'word0 word1 word2 '), (60.0, 'word0 word1 word2 word3 ')], random.Random(0),
                                latency_s=(0.1, 0.1))}
    answers = {'n': 0}
    asked = []

    def hook(round_file):
        rows = read(round_file)
        asked.extend(rows)
        answers['n'] += 1
        act = {**mark, 'spans': [f'word{answers["n"] - 1}']} if answers['n'] <= 2 else IDLE
        return write_labels(tmp_path / f'l{answers["n"]}.jsonl', [{'point_id': r['point_id'], 'action': act} for r in rows])

    rates = AskRates(first_n=1, pause=0.0, revision=0.0, chunk=0.0, restart=0.0, cap=1)
    res = drive(runs, tmp_path / 'w', hook, ask_rates=rates, seed=1)
    pts = runs['s'].points
    follow = [p for p in pts if p.trigger == 'followup']
    assert [p.trigger for p in pts][1:3] == ['followup', 'followup'], [p.trigger for p in pts]
    assert len(asked) >= 3  # the follow-ups were asked although first_n and the cap are used up
    unsel = {(u['session_id'], u['index']) for u in res['unselected']}
    assert all(('s', p.index) not in unsel for p in follow)
