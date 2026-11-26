import json
import shutil

import pytest

from app.contract import contract_fingerprint
from app.synth.evalset import build_eval
from app.synth.labeler import TEACHER_RULES_HASH


def rows_of(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def idle_labeler(stream_text):
    return {'action': 'idle'}


def test_rows_shape_and_first_event(tmp_path, trace_small):
    out = tmp_path / 'eval.jsonl'
    n = build_eval([trace_small], tmp_path / 'w', None, out, labeler=idle_labeler)
    rows = rows_of(out)
    assert n == len(rows) > 0
    for r in rows:
        assert set(r) == {'point_id', 'session_id', 'stream_text', 'gold', 'condition', 'contract_fingerprint',
                          'rules_hash'}
        assert r['contract_fingerprint'] == contract_fingerprint('v3')
        assert r['rules_hash'] == TEACHER_RULES_HASH
        assert r['session_id'] == 'fixture-small'
        assert r['point_id'] == f"fixture-small:{r['point_id'].split(':')[1]}"
        assert r['stream_text'].startswith('<stream_event index=0 ')
        c = r['condition']
        assert c['moment'] in ('just_typed', 'after_pause', 'tool_result', 'followup', 'restart')
        assert c['doc_len_bucket'] in ('<30', '30-100', '100-300', '300+')
        assert c['entity_kind'] == 'none'
        assert c['instruction_position'] == 'unknown'
        assert c['session_kind'] == 'real'


def test_prior_gold_actions_in_later_prompts_and_entity_kind(tmp_path, trace_small):
    seen = []

    def labeler(stream_text):
        seen.append(stream_text)
        return {'action': 'mark', 'kind': 'filler', 'span': 'plan', 'style': 'highlight'} \
            if len(seen) == 1 else {'action': 'idle'}

    out = tmp_path / 'eval.jsonl'
    build_eval([trace_small], tmp_path / 'w', None, out, labeler=labeler)
    rows = rows_of(out)
    assert len(rows) >= 2
    assert '<assistant_action' not in rows[0]['stream_text']
    assert '"spans": ["plan"]' in rows[1]['stream_text']
    assert rows[0]['condition']['entity_kind'] == 'filler'
    assert rows[1]['gold'] == {'action': 'idle'}
    assert rows[1]['condition']['entity_kind'] == 'filler'  # prior mark carries over to idle


def test_refuses_other_fingerprint(tmp_path, trace_small):
    bad = tmp_path / 'bad.json'
    data = json.loads(trace_small.read_text())
    data['fingerprint'] = 'deadbeef'
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='fingerprint'):
        build_eval([bad], tmp_path / 'w', None, tmp_path / 'e.jsonl', labeler=idle_labeler)
    assert not (tmp_path / 'e.jsonl').exists()


def test_drive_hook_and_dropped_points_excluded(tmp_path, trace_small):
    state = {'first': None}

    def hook(round_file):
        rows = [json.loads(l) for l in round_file.read_text().splitlines()]
        out = round_file.with_suffix('.labels')
        lines = []
        for r in rows:
            if state['first'] is None:
                state['first'] = r['point_id']
            if r['point_id'] == state['first']:
                a = {'action': 'mark', 'kind': 'x', 'span': 'not in text', 'style': 'highlight'}  # fails checks
            else:
                a = {'action': 'idle'}
            lines.append(json.dumps({'point_id': r['point_id'], 'action': a}))
        out.write_text('\n'.join(lines) + '\n')
        return out

    out = tmp_path / 'eval.jsonl'
    n = build_eval([trace_small], tmp_path / 'w', hook, out)
    ref = tmp_path / 'ref.jsonl'
    build_eval([trace_small], tmp_path / 'w2', None, ref, labeler=idle_labeler)
    # the first point fails its check twice and is dropped; later points still exist
    assert n == len(rows_of(ref)) - 1
    assert 'fixture-small:0' not in {r['point_id'] for r in rows_of(out)}


def test_two_traces_same_dir_names_and_count(tmp_path, trace_small):
    copy = tmp_path / 'other.json'
    data = json.loads(trace_small.read_text())
    data['session_id'] = 'other'
    copy.write_text(json.dumps(data))
    out = tmp_path / 'eval.jsonl'
    n = build_eval([trace_small, copy], tmp_path / 'w', None, out, labeler=idle_labeler)
    assert {r['session_id'] for r in rows_of(out)} == {'fixture-small', 'other'}
    assert n % 2 == 0


def test_ignored_ops_are_loud_and_recorded(tmp_path, capsys, trace_small):
    data = json.loads(trace_small.read_text())
    data['ops'] += [{'op': 'tool', 't_ms': 1, 'tool_id': 'lookup_0', 'text': 'x', 'status': 'lookup_ready'},
                    {'op': 'restore', 't_ms': 2}, {'op': 'restore', 't_ms': 3},
                    {'op': 'action', 'action': {'action': 'idle'}}]
    t = tmp_path / 'noisy.json'
    t.write_text(json.dumps(data))
    out = tmp_path / 'eval.jsonl'
    n = build_eval([t], tmp_path / 'w', None, out, labeler=idle_labeler)
    assert n > 0
    err = capsys.readouterr().err
    assert 'WARNING' in err and 'fixture-small' in err and 'restore=2' in err and 'tool=1' in err
    side = json.loads((tmp_path / 'eval.jsonl.warnings.json').read_text())
    assert side[0]['session_id'] == 'fixture-small'
    assert side[0]['ignored_ops'] == {'tool': 1, 'restore': 2, 'action': 1}


def test_clean_trace_has_no_sidecar(tmp_path, capsys, trace_small):
    out = tmp_path / 'eval.jsonl'
    build_eval([trace_small], tmp_path / 'w', None, out, labeler=idle_labeler)
    assert capsys.readouterr().err == ''
    assert not (tmp_path / 'eval.jsonl.warnings.json').exists()


def test_empty_trace_warns(tmp_path, capsys, trace_small):
    data = json.loads(trace_small.read_text())
    data.update(snapshots=[], points=[], ops=[])
    t = tmp_path / 'empty.json'
    t.write_text(json.dumps(data))
    n = build_eval([t], tmp_path / 'w', None, tmp_path / 'eval.jsonl', labeler=idle_labeler)
    assert n == 0
    assert 'zero snapshots' in capsys.readouterr().err
    issues = json.loads((tmp_path / 'eval.jsonl.warnings.json').read_text())[0]['issues']
    assert 'zero snapshots' in issues and 'zero recorded points' in issues


# ---------- final review: trace fingerprints (I2), moments (I3), canonical gold ----------

V2_0_FINGERPRINT = 'eb353b57a1ea8621169209b6d94a43996c963b7aabf378abfce0f4482f097d88'


def test_traces_recorded_on_the_v2_0_contract_are_accepted(tmp_path, trace_small):
    from app.synth.evalset import TRACE_COMPATIBLE_FINGERPRINTS
    assert TRACE_COMPATIBLE_FINGERPRINTS == {V2_0_FINGERPRINT, contract_fingerprint()}
    old = tmp_path / 'old.json'
    data = json.loads(trace_small.read_text())
    data['fingerprint'] = V2_0_FINGERPRINT
    old.write_text(json.dumps(data))
    out = tmp_path / 'eval.jsonl'
    assert build_eval([old], tmp_path / 'w', None, out, labeler=idle_labeler) > 0
    assert all(r['contract_fingerprint'] == contract_fingerprint('v3') for r in rows_of(out))  # rows: current only


def test_followup_and_restart_points_get_their_own_moment():
    from app.synth.evalset import condition_for
    from app.synth.points import LabeledPoint
    def moment(trigger):
        return condition_for(LabeledPoint('s', 0, 0.0, trigger, 1, 'x', {'action': 'idle'}, 0))['moment']
    assert [moment(t) for t in ('followup', 'restart', 'pause', 'tool', 'chunk', 'revision')] == [
        'followup', 'restart', 'after_pause', 'tool_result', 'just_typed', 'just_typed']


def test_gold_is_canonical(tmp_path, trace_small):
    out = tmp_path / 'eval.jsonl'
    build_eval([trace_small], tmp_path / 'w', None, out,
               labeler=lambda t: {'style': 'highlight', 'span': 'plan', 'kind': 'filler', 'action': 'mark'})
    assert rows_of(out)[0]['gold'] == {'action': 'mark', 'kind': 'filler', 'spans': ['plan'], 'style': 'highlight'}
