import json
import random

from app.synth.batch_labeler import RoundState, drive, export_round, import_round
from app.synth.labeler import TEACHER_RULES
from app.schema import system_prompt
from app.synth.points import SessionRun, ToolScript, run_session


def burst(text, start, step=0.2):
    return [(start + step * (i + 1), text[:i + 1]) for i in range(len(text))]


def keys(text='underline every um please. one two three four five six '):
    return burst(text, 0.0) + [(len(text) * 0.2 + 30.0, text + 'seven ')]


def make_runs(n=3, tools=()):
    return {f'cat-secret-{i}': SessionRun(f'cat-secret-{i}', keys(), random.Random(i), tools) for i in range(n)}


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def write_labels(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def hook_with(decide, tmp_path):
    n = {'i': 0}

    def hook(round_file):
        n['i'] += 1
        rows = read(round_file)
        return write_labels(tmp_path / f'labels_{n["i"]}.jsonl',
                            [{'point_id': r['point_id'], 'action': decide(r, n['i'])} for r in rows])
    return hook


def test_export_rows_are_blind_and_rules_file_written(tmp_path):
    runs = make_runs()
    out = tmp_path / 'r1.jsonl'
    assert export_round(runs, out, state=RoundState()) == 3
    rows = read(out)
    assert all(set(r) == {'point_id', 'stream_text'} for r in rows)
    blob = out.read_text()
    assert 'cat-secret' not in blob
    assert len({r['point_id'] for r in rows}) == 3
    assert (tmp_path / 'rules.md').read_text() == system_prompt('v2') + '\n' + TEACHER_RULES


def test_export_respects_max_items_and_reexports_pending_without_advancing(tmp_path):
    runs = make_runs()
    state = RoundState()
    assert export_round(runs, tmp_path / 'a.jsonl', max_items=2, state=state) == 2
    assert export_round(runs, tmp_path / 'b.jsonl', max_items=2, state=state) == 2
    a, b = read(tmp_path / 'a.jsonl'), read(tmp_path / 'b.jsonl')
    assert a == b  # same pending points, unchanged


def test_idle_hook_drives_sessions_to_completion_in_expected_rounds(tmp_path):
    expected = max(len(run_session(f'cat-secret-{i}', keys(), lambda _t: {'action': 'idle'}, random.Random(i))[0])
                   for i in range(3))
    runs = make_runs()
    result = drive(runs, tmp_path / 'work', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))
    assert result['rounds'] == expected
    assert result['accepted'] >= 3 * 1 and result['dropped'] == 0
    assert all(len(r.points) > 0 for r in runs.values())
    assert (tmp_path / 'work' / 'state.json').exists()


def test_bad_span_is_reexported_with_problem_then_dropped_after_two_failures(tmp_path):
    runs = make_runs(1)
    seen = []

    def decide(row, i):
        seen.append(row)
        if i <= 2:
            return {'action': 'mark', 'kind': 'filler', 'span': 'zzz', 'style': 'highlight'}
        return {'action': 'idle'}

    result = drive(runs, tmp_path / 'work', hook_with(decide, tmp_path))
    assert 'problem' not in seen[0] and 'problem' in seen[1]
    assert seen[0]['point_id'] == seen[1]['point_id'] and set(seen[1]) == {'point_id', 'stream_text', 'problem'}
    assert seen[2]['point_id'] != seen[0]['point_id']
    assert result['failed_checks'] == 2 and result['dropped'] == 1
    assert result['dropped_points'] == [{'session_id': 'cat-secret-0', 'index': 0, 'reason': 'failed-checks'}]
    run = runs['cat-secret-0']
    assert run.points[0].action == {'action': 'idle'} and 'label-failed' in run.dropped
    assert len(run.points) > 1  # session continued past the dropped point


def test_invalid_sentinel_counts_invalid(tmp_path):
    runs = make_runs(1)
    result = drive(runs, tmp_path / 'work',
                   hook_with(lambda r, i: {'action': 'invalid', 'raw': 'x'} if i <= 2 else {'action': 'idle'}, tmp_path))
    assert result['invalid'] == 2 and result['dropped'] == 1


def test_delegate_produces_later_tool_point(tmp_path):
    tools = [ToolScript('capital', 'Cairo is the capital.', delay_s=1.0)]
    text = 'what is the capital of Egypt right now '
    runs = {'s': SessionRun('s', burst(text, 0.0) + [(40.0, text + 'and more words ')], random.Random(0), tools)}
    first = {'done': False}

    def decide(row, i):
        if not first['done']:
            first['done'] = True
            return {'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'capital of Egypt'}}
        return {'action': 'idle'}

    streams = []
    hook = hook_with(lambda r, i: (streams.append(r['stream_text']), decide(r, i))[1], tmp_path)
    drive(runs, tmp_path / 'work', hook)
    assert any('source=tool' in s for s in streams[1:])


def test_import_ignores_unknown_point_ids_and_reports(tmp_path):
    runs = make_runs(1)
    state = RoundState()
    export_round(runs, tmp_path / 'r.jsonl', state=state)
    pid = read(tmp_path / 'r.jsonl')[0]['point_id']
    labels = write_labels(tmp_path / 'l.jsonl', [{'point_id': 'deadbeef', 'action': {'action': 'idle'}},
                                                 {'point_id': pid, 'action': {'action': 'idle'}}])
    res = import_round(runs, labels, state=state)
    assert res['unknown'] == 1 and res['accepted'] == 1 and res['invalid'] == 0 and res['failed_checks'] == 0
    # answering the same point twice is unknown, not a crash
    assert import_round(runs, labels, state=state)['unknown'] == 2


def test_missing_label_counts_as_attempt_so_drive_terminates(tmp_path):
    runs = make_runs(1)
    state = RoundState()
    export_round(runs, tmp_path / 'r.jsonl', state=state)
    empty = write_labels(tmp_path / 'l.jsonl', [])
    assert import_round(runs, empty, state=state)['invalid'] == 1


def test_rows_sorted_by_point_id_and_unfinished_reported(tmp_path):
    runs = make_runs(3)
    export_round(runs, tmp_path / 'r.jsonl', state=RoundState())
    ids = [r['point_id'] for r in read(tmp_path / 'r.jsonl')]
    assert ids == sorted(ids)
    res = drive(make_runs(3), tmp_path / 'w', hook_with(lambda r, i: {'action': 'idle'}, tmp_path), max_rounds=1)
    assert res['unfinished'] == ['cat-secret-0', 'cat-secret-1', 'cat-secret-2']
    full = drive(make_runs(3), tmp_path / 'w2', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))
    assert full['unfinished'] == []


# --- final review: canonical labels (I1) ---------------------------------------------

def test_import_round_stores_the_canonical_label_and_rejects_extra_keys(tmp_path):
    runs = make_runs(2)
    state = RoundState()
    export_round(runs, tmp_path / 'r.jsonl', state=state)
    pids = {sid: state.pending[sid].point_id for sid in runs}
    scrambled = {'args': {'query': 'capital of austria'}, 'tool': 'lookup', 'action': 'delegate'}
    extra = {'action': 'idle', 'why': 'nothing to do'}
    labels = write_labels(tmp_path / 'l.jsonl', [{'point_id': pids['cat-secret-0'], 'action': scrambled},
                                                 {'point_id': pids['cat-secret-1'], 'action': extra}])
    res = import_round(runs, labels, state=state)
    assert res['accepted'] == 1 and res['failed_checks'] == 1
    stored = runs['cat-secret-0'].points[-1].action
    assert list(stored) == ['action', 'tool', 'args'] and stored == {**scrambled}
    assert 'why' in state.pending['cat-secret-1'].problem  # the labeler is told which key to drop


# --- final review I7: deterministic point ids, answers log, resume ---------------------

def test_point_ids_are_derived_from_the_seed():
    assert RoundState(seed=3).point_id('s', 1) == RoundState(seed=3).point_id('s', 1)
    assert RoundState(seed=3).point_id('s', 1) != RoundState(seed=4).point_id('s', 1)


def test_every_accepted_answer_is_logged_as_it_is_accepted(tmp_path):
    import hashlib
    runs = make_runs(2)
    drive(runs, tmp_path / 'w', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))
    log = read(tmp_path / 'w' / 'answers.jsonl')
    assert len(log) == sum(len(r.points) for r in runs.values())
    for e in log:
        p = runs[e['session_id']].points[e['index']]
        assert set(e) == {'session_id', 'index', 'stream_sha', 'action'} and e['action'] == {'action': 'idle'}
        assert e['stream_sha'] == hashlib.sha256(p.stream_text.encode()).hexdigest()


def test_drive_refuses_a_used_work_dir_without_resume(tmp_path):
    import pytest
    drive(make_runs(1), tmp_path / 'w', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))
    with pytest.raises(FileExistsError, match='resume'):
        drive(make_runs(1), tmp_path / 'w', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))


def test_resume_replays_logged_answers_without_asking_again(tmp_path):
    full = make_runs(2)
    drive(full, tmp_path / 'a', hook_with(lambda r, i: {'action': 'idle'}, tmp_path))
    first = make_runs(2)
    asked = []

    def dying(round_file):
        if len(asked) == 2:
            raise KeyboardInterrupt
        asked.append(read(round_file))
        return hook_with(lambda r, i: {'action': 'idle'}, tmp_path / 'x')(round_file)
    (tmp_path / 'x').mkdir()
    import pytest
    with pytest.raises(KeyboardInterrupt):
        drive(first, tmp_path / 'b', dying)
    again = make_runs(2)
    rounds = []
    res = drive(again, tmp_path / 'b', lambda f: rounds.append(f.name) or
                hook_with(lambda r, i: {'action': 'idle'}, tmp_path / 'x')(f), resume=True)
    assert rounds[0] == 'round_004.jsonl' and res['replayed'] == 4  # round 3 was written, never answered
    for sid in full:
        assert [(p.index, p.stream_text, p.action) for p in again[sid].points] == \
            [(p.index, p.stream_text, p.action) for p in full[sid].points]
    assert (tmp_path / 'a' / 'answers.jsonl').read_text() == (tmp_path / 'b' / 'answers.jsonl').read_text()
