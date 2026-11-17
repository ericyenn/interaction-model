import csv
import json

import pytest

from app.model_schema import Event, PriorAction, render_stream
from app.synth.review import COLUMNS, export_review, ingest_review, review_load, review_stats


def ev(i, text, state='active', source='user', revised=False, tool_id=None, status=None, t=300):
    return Event(index=i, t_ms=t, source=source, state=state, revised=revised, text=text,
                 tool_id=tool_id, status=status)


def mark(span):
    return {'action': 'mark', 'kind': 'filler', 'span': span, 'style': 'highlight'}


IDLE = {'action': 'idle'}


def point(session, index, events, action, prior=(), excluded=None):
    p = {'session_id': session, 'index': index, 't': 1.0 + index, 'trigger': 'chunk', 'event_id': index,
         'stream_text': render_stream(list(events), list(prior)), 'action': action, 'skipped_ahead': 0,
         'point_id': f'{session}:{index}', 'contract_fingerprint': 'fp'}
    if excluded is not None:
        p['excluded'] = excluded
    return p


def write(path, points):
    path.write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in points), encoding='utf-8')


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


TEXT = 'underline every um please. so um this is great'
E0 = [ev(0, TEXT)]


def make_points(n_idle=20):
    pts = [
        point('s1', 0, E0, mark('um')),                                  # gold non-idle
        point('s1', 1, E0, IDLE),                                        # idle, passes
        point('s2', 0, E0, mark('banana')),                              # check fails (span absent)
        point('s2', 1, E0, {'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'capital of austria'}}),
    ]
    pts += [point('s3', i, E0, IDLE) for i in range(n_idle)]
    return pts


def test_exports_all_non_idle_and_all_failing(tmp_path):
    pts = make_points(0)
    write(tmp_path / 'p.jsonl', pts)
    n = export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv', idle_sample=0.0)
    ids = {r['point_id'] for r in read_csv(tmp_path / 'r.csv')}
    assert n == 3 and ids == {'s1:0', 's2:0', 's2:1'}
    bad = [r for r in read_csv(tmp_path / 'r.csv') if r['point_id'] == 's2:0'][0]
    assert bad['check_problems']


def test_idle_failing_check_always_exported(tmp_path):
    # idle that is wrong is impossible via check_point, so use a malformed action instead
    pts = [point('s', 0, E0, {'action': 'mark'})]
    write(tmp_path / 'p.jsonl', pts)
    assert export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv', idle_sample=0.0) == 1


def test_idle_sample_size_deterministic_and_order_independent(tmp_path):
    pts = make_points(40)
    write(tmp_path / 'a.jsonl', pts)
    write(tmp_path / 'b.jsonl', list(reversed(pts)))
    idle_total = 41  # 40 in s3 plus s1:1
    expect = round(0.15 * idle_total)
    n1 = export_review(tmp_path / 'a.jsonl', tmp_path / 'a.csv', seed=3)
    n2 = export_review(tmp_path / 'b.jsonl', tmp_path / 'b.csv', seed=3)
    assert n1 == n2 == 3 + expect
    assert abs(n1 - 3 - 0.15 * idle_total) <= 1
    assert [r['point_id'] for r in read_csv(tmp_path / 'a.csv')] == [r['point_id'] for r in read_csv(tmp_path / 'b.csv')]
    export_review(tmp_path / 'a.jsonl', tmp_path / 'c.csv', seed=4)
    assert [r['point_id'] for r in read_csv(tmp_path / 'c.csv')] != [r['point_id'] for r in read_csv(tmp_path / 'a.csv')]


def test_excluded_skipped_and_rows_ordered_by_session_then_index(tmp_path):
    pts = [point('b', 2, E0, mark('um')), point('a', 10, E0, mark('um')), point('a', 2, E0, mark('um')),
           point('a', 3, E0, mark('um'), excluded=True)]
    write(tmp_path / 'p.jsonl', pts)
    export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv')
    assert [r['point_id'] for r in read_csv(tmp_path / 'r.csv')] == ['a:2', 'a:10', 'b:2']


def test_columns_bom_and_human_readable_cells(tmp_path):
    events = [ev(0, 'love apples and', t=650), ev(1, 'love apples and', state='paused', revised=True, t=1800),
              ev(2, 'answer: red', source='tool', tool_id='lookup_0', status='lookup_ready', t=2000),
              ev(3, 'love apples and\nnew line “q”', revised=True, t=2300)]
    prior = [PriorAction(0, mark('apples'))]
    write(tmp_path / 'p.jsonl', [point('s', 4, events, mark('um'), prior=prior)])
    export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv')
    assert (tmp_path / 'r.csv').read_bytes().startswith(b'\xef\xbb\xbf')
    (row,) = read_csv(tmp_path / 'r.csv')
    assert list(row) == COLUMNS == ['point_id', 'session_id', 'trigger', 'current_text', 'recent_events',
                                    'prior_actions', 'gold_action', 'check_problems', 'verdict', 'fixed_action']
    assert row['current_text'] == 'love apples and\nnew line “q”'
    assert '[+1800ms] PAUSED' in row['recent_events']
    assert 'tool lookup_0 ready: "answer: red"' in row['recent_events']
    assert '[+650ms]' not in row['recent_events']  # only the last 3 events
    assert row['prior_actions'] == 'after 0: mark "apples"'
    assert json.loads(row['gold_action']) == mark('um')
    assert row['verdict'] == '' and row['fixed_action'] == ''
    assert '<stream_event' not in ''.join(row.values())


def test_review_load(tmp_path):
    write(tmp_path / 'p.jsonl', make_points(0))
    assert review_load(tmp_path / 'p.jsonl', idle_sample=0.0) == {'s1': 1, 's2': 2}


def export_and_mark(tmp_path, pts, verdicts, fixed=None):
    write(tmp_path / 'p.jsonl', pts)
    export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv', idle_sample=0.0)
    rows = read_csv(tmp_path / 'r.csv')
    for r in rows:
        r['verdict'] = verdicts.get(r['point_id'], '')
        r['fixed_action'] = (fixed or {}).get(r['point_id'], '')
    with open(tmp_path / 'rev.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_ingest_ok_fix_drop_unreviewed_and_not_in_sheet(tmp_path):
    pts = [point('s', i, E0, mark('um')) for i in range(4)] + [point('s', 9, E0, IDLE)]
    export_and_mark(tmp_path, pts,
                    {'s:0': ' OK ', 's:1': 'Fix', 's:2': 'DROP', 's:3': ''},
                    {'s:1': json.dumps(mark('please'))})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts == {'ok': 1, 'fixed': 1, 'dropped': 1, 'unreviewed': 1, 'not_in_sheet': 1,
                      'fix_rejected': 0, 'conflict': 0, 'unknown': 0, 'excluded': 0, 'id_mismatch_warning': 0}
    out = {p['point_id']: p for p in read_jsonl(tmp_path / 'out.jsonl')}
    assert set(out) == {'s:0', 's:1', 's:3', 's:9'}
    assert out['s:0']['review'] == 'ok'
    # the fix is stored canonical (final review I1): the legacy single span becomes `spans`
    assert out['s:1']['review'] == 'fixed' and out['s:1']['action'] == {
        'action': 'mark', 'kind': 'filler', 'spans': ['please'], 'style': 'highlight'}
    assert out['s:3']['review'] == 'unreviewed' and out['s:9']['review'] == 'unreviewed'
    assert out['s:0']['contract_fingerprint'] == 'fp'


def test_bad_fix_rejected_and_reported(tmp_path):
    pts = [point('s', 0, E0, mark('um')), point('s', 1, E0, mark('um')), point('s', 2, E0, mark('um'))]
    export_and_mark(tmp_path, pts, {'s:0': 'fix', 's:1': 'fix', 's:2': 'fix'},
                    {'s:0': json.dumps(mark('banana')), 's:1': 'not json', 's:2': ''})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts['fix_rejected'] == 3 and counts['fixed'] == 0
    out = read_jsonl(tmp_path / 'out.jsonl')
    assert [p['action'] for p in out] == [mark('um')] * 3  # unchanged
    assert all(p['review'] == 'fix_rejected' and p['review_note'] for p in out)
    assert [p['rejected_fix'] for p in out] == [json.dumps(mark('banana')), 'not json', '']
    write(tmp_path / 'stats_in.jsonl', out)
    assert review_stats(tmp_path / 'stats_in.jsonl')['mark'] == {
        'reviewed': 0, 'unreviewed': 0, 'fix_rejected': 3, 'excluded': 0}
    report = json.loads((tmp_path / 'out.jsonl.fix_rejected.json').read_text())
    assert {r['point_id'] for r in report} == {'s:0', 's:1', 's:2'} and all(r['reason'] for r in report)


def test_unknown_ids_and_bad_verdict(tmp_path):
    export_and_mark(tmp_path, [point('s', 0, E0, mark('um'))], {'s:0': 'maybe'})
    with open(tmp_path / 'rev.csv', 'a', newline='', encoding='utf-8-sig') as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writerow({'point_id': 'zzz:1', 'verdict': 'ok'})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts['unknown'] == 1 and counts['unreviewed'] == 1 and counts['ok'] == 0


def test_round_trip_all_ok_loses_nothing(tmp_path):
    pts = make_points(10)
    write(tmp_path / 'p.jsonl', pts)
    n = export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv')
    rows = read_csv(tmp_path / 'r.csv')
    assert len(rows) == n
    for r in rows:
        r['verdict'] = 'ok'
    with open(tmp_path / 'rev.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts['ok'] == n and counts['not_in_sheet'] == len(pts) - n
    out = {p['point_id']: p for p in read_jsonl(tmp_path / 'out.jsonl')}
    assert len(out) == len(pts)
    for r in rows:
        assert out[r['point_id']]['review'] == 'ok'
    for p in pts:  # every original field survives
        assert {k: out[p['point_id']][k] for k in p} == p
    stats = review_stats(tmp_path / 'out.jsonl')
    assert stats['mark'] == {'reviewed': 2, 'unreviewed': 0, 'fix_rejected': 0, 'excluded': 0}
    assert stats['idle']['unreviewed'] > 0


def test_missing_point_id_column_raises(tmp_path):
    write(tmp_path / 'p.jsonl', make_points(0))
    (tmp_path / 'bad.csv').write_text('a,b\n1,2\n', encoding='utf-8')
    with pytest.raises(ValueError):
        ingest_review(tmp_path / 'p.jsonl', tmp_path / 'bad.csv', tmp_path / 'o.jsonl')


def test_formula_cells_neutralised_and_round_trip(tmp_path):
    pts = [point('s', 0, [ev(0, '=SUM(1,2) now')], mark('now')),
           point('s', 1, [ev(0, '-5 dollars um')], mark('um')),
           point('s', 2, [ev(0, '@alex um')], mark('um'))]
    write(tmp_path / 'p.jsonl', pts)
    export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv')
    rows = read_csv(tmp_path / 'r.csv')
    assert [r['current_text'] for r in rows] == [' =SUM(1,2) now', ' -5 dollars um', ' @alex um']
    for r in rows:
        for col in ('current_text', 'recent_events', 'prior_actions', 'gold_action', 'check_problems'):
            assert r[col][:1] not in ('=', '+', '-', '@', '\t', '\r')
        r['verdict'] = 'ok'
    with open(tmp_path / 'rev.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'o.jsonl')['ok'] == 3


def test_ingest_header_crlf_blank_rows_and_missing_columns(tmp_path):
    write(tmp_path / 'p.jsonl', [point('s', 0, E0, mark('um'))])
    (tmp_path / 'x.csv').write_bytes(' Point_ID , VERDICT \r\ns:0,ok\r\n,\r\n'.encode('utf-8-sig'))
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'x.csv', tmp_path / 'o.jsonl')
    assert counts['ok'] == 1 and counts['unknown'] == 0
    (tmp_path / 'y.csv').write_text('point_id\ns:0\n', encoding='utf-8')
    with pytest.raises(ValueError, match='verdict'):
        ingest_review(tmp_path / 'p.jsonl', tmp_path / 'y.csv', tmp_path / 'o.jsonl')


def test_duplicate_point_ids_raise(tmp_path):
    write(tmp_path / 'p.jsonl', [point('s', 0, E0, IDLE), point('s', 0, E0, IDLE)])
    with pytest.raises(ValueError, match='duplicate'):
        export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv')


def test_excluded_counted_separately_and_kept(tmp_path):
    write(tmp_path / 'p.jsonl', [point('s', 0, E0, mark('um'), excluded=True), point('s', 1, E0, mark('um'))])
    export_and_mark(tmp_path, [point('s', 0, E0, mark('um'), excluded=True), point('s', 1, E0, mark('um'))],
                    {'s:1': 'ok'})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'o.jsonl')
    assert counts['excluded'] == 1 and counts['not_in_sheet'] == 0 and counts['unreviewed'] == 0
    out = {p['point_id']: p for p in read_jsonl(tmp_path / 'o.jsonl')}
    assert out['s:0']['excluded'] is True and 'review' not in out['s:0']
    assert review_stats(tmp_path / 'o.jsonl')['mark'] == {
        'reviewed': 1, 'unreviewed': 0, 'fix_rejected': 0, 'excluded': 1}


def test_id_mismatch_warning(tmp_path, capsys):
    export_and_mark(tmp_path, [point('s', 0, E0, mark('um')), point('s', 1, E0, mark('um'))],
                    {'s:0': 'ok', 's:1': 'ok'})
    rows = read_csv(tmp_path / 'rev.csv')
    rows[1]['point_id'] = '1:02'  # a spreadsheet rewrote the id
    with open(tmp_path / 'rev.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'o.jsonl')
    assert counts['unknown'] == 1 and counts['id_mismatch_warning'] == 1
    assert 'WARNING' in capsys.readouterr().err


# --- final review: canonical fixed_action (I1) ------------------------------------------

def test_fixed_action_is_stored_canonical_and_extra_keys_are_rejected(tmp_path):
    pts = [point('s', 0, E0, mark('um')), point('s', 1, E0, mark('um'))]
    scrambled = '{"style": "highlight", "spans": ["um"], "kind": "filler", "action": "mark"}'
    extra = '{"action": "mark", "kind": "filler", "spans": ["um"], "style": "highlight", "note": "x"}'
    export_and_mark(tmp_path, pts, {'s:0': 'fix', 's:1': 'fix'}, {'s:0': scrambled, 's:1': extra})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts['fixed'] == 1 and counts['fix_rejected'] == 1
    out = {p['point_id']: p for p in read_jsonl(tmp_path / 'out.jsonl')}
    assert list(out['s:0']['action']) == ['action', 'kind', 'spans', 'style']
    assert out['s:1']['review'] == 'fix_rejected' and 'note' in out['s:1']['review_note']


def test_ingest_preserves_the_rules_hash(tmp_path):
    pts = [{**point('s', 0, E0, mark('um')), 'rules_hash': 'abc'}, {**point('s', 1, E0, mark('um')), 'rules_hash': 'abc'}]
    export_and_mark(tmp_path, pts, {'s:0': 'ok', 's:1': 'fix'}, {'s:1': json.dumps(mark('please'))})
    ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert [p['rules_hash'] for p in read_jsonl(tmp_path / 'out.jsonl')] == ['abc', 'abc']


# --- final review: ok + fixed_action is a conflict (10), always-sampled triggers (11) ----

def test_ok_with_a_fixed_action_is_a_conflict_kept_out_of_training_and_warned(tmp_path, capsys):
    pts = [point('s', 0, E0, mark('um')), point('s', 1, E0, mark('um'))]
    export_and_mark(tmp_path, pts, {'s:0': 'ok', 's:1': 'ok'}, {'s:1': json.dumps(mark('please'))})
    counts = ingest_review(tmp_path / 'p.jsonl', tmp_path / 'rev.csv', tmp_path / 'out.jsonl')
    assert counts['ok'] == 1 and counts['conflict'] == 1
    out = {p['point_id']: p for p in read_jsonl(tmp_path / 'out.jsonl')}
    assert out['s:1']['review'] == 'conflict' and out['s:1']['action'] == mark('um')
    err = capsys.readouterr().err
    assert 'WARNING' in err and 's:1' in err and 's:0' not in err


def test_followup_idles_are_always_in_the_sheet(tmp_path):
    pts = [point('s', i, E0, IDLE) for i in range(10)]
    for p in pts[:3]:
        p['trigger'] = 'followup'
    write(tmp_path / 'p.jsonl', pts)
    assert export_review(tmp_path / 'p.jsonl', tmp_path / 'r.csv', idle_sample=0.0) == 3
    assert {r['point_id'] for r in read_csv(tmp_path / 'r.csv')} == {'s:0', 's:1', 's:2'}
    assert export_review(tmp_path / 'p.jsonl', tmp_path / 'r2.csv', idle_sample=0.0, always_triggers=()) == 0
    assert review_load(tmp_path / 'p.jsonl', idle_sample=0.0) == {'s': 3}
