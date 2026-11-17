import json
import random

import pytest

from app.contract import contract_fingerprint
from app.model_schema import PREDICT_MARKER
from app.schema import normalize_mark, parse_action
from app.synth import build
from app.synth.build import (assert_coverage, build_sft, dedupe_against_eval, generate,
                             real_stream_counter)
from app.synth.labeler import TEACHER_RULES_HASH
from app.synth.scenarios import COVERAGE, Scenario, scenario_to_json

FP = contract_fingerprint()
RH = TEACHER_RULES_HASH
IDLE = {'action': 'idle'}
MARK = {'action': 'mark', 'kind': 'name', 'span': 'x', 'style': 'underline'}


def stream(text):
    return f'<stream_event index=0 t+0ms source=user state=active revised=false>\n{text[:20]}\n</stream_event>' \
           f'\n<current_text>\n{text}\n</current_text>\n{PREDICT_MARKER}'


def pt(sid, i, text, action=IDLE, **kw):
    return {'session_id': sid, 'index': i, 't': 1.0, 'trigger': 'chunk', 'event_id': i, 'stream_text': stream(text),
            'action': action, 'skipped_ahead': 0, 'point_id': f'{sid}:{i}', 'excluded': False,
            'contract_fingerprint': FP, 'rules_hash': RH, **kw}


def write(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def words(n, tag='w'):
    return ' '.join(f'{tag}{i}' for i in range(n))


def fake_general(n, seed):
    return [{'messages': [{'role': 'user', 'content': f'q{i}'}, {'role': 'assistant', 'content': f'a{i}'}]}
            for i in range(n)]


# ---------- dedupe ----------

def test_dedupe_removes_whole_session_for_exact_copy_and_near_dup_and_keeps_different():
    base = words(30)
    near = ' '.join(base.split()[:24])  # 17 of 23 shingles: Jaccard about 0.74
    eval_rows = [pt('e1', 0, base)]
    train = [
        pt('exact', 0, 'short start'), pt('exact', 1, '  ' + base.upper().replace('W', 'w') + '\n'),
        pt('near', 0, near), pt('near', 1, near + ' more'),
        pt('other', 0, words(30, 'zz')), pt('other', 1, words(31, 'zz')),
    ]
    kept, removed = dedupe_against_eval(train, eval_rows)
    assert {r['session_id'] for r in kept} == {'other'} and len(kept) == 2  # never half a session
    assert sorted(removed) == ['exact', 'near']


def test_dedupe_below_threshold_is_kept():
    base = words(30)
    low = ' '.join(base.split()[:20])  # 13 of 23 shingles: about 0.57
    kept, removed = dedupe_against_eval([pt('a', 0, low)], [pt('e', 0, base)])
    assert len(kept) == 1 and removed == []


# ---------- build_sft ----------

def sft(tmp_path, rows, eval_rows=None, **kw):
    pts = write(tmp_path / 'pts.jsonl', rows)
    ev = write(tmp_path / 'ev.jsonl', eval_rows) if eval_rows is not None else None
    kw.setdefault('general_loader', fake_general)
    if 'tags_path' not in kw:  # every session a plain training scenario
        sids = {r['session_id'] for r in rows}
        (tmp_path / 'auto_tags.json').write_text(json.dumps(
            {s: {'category': 'cat', 'split': 'train', 'noise': {}} for s in sids}))
        kw['tags_path'] = tmp_path / 'auto_tags.json'
    res = build_sft(pts, ev, tmp_path / 'train.jsonl', tmp_path / 'eval.jsonl', **kw)
    return res, read(tmp_path / 'train.jsonl'), read(tmp_path / 'eval.jsonl')


def varied(n_idle, n_mark, prefix='s'):
    rows = []
    for i in range(n_idle):
        rows.append(pt(f'{prefix}i{i % 7}', i, f'idle text number {i} ' + words(5, f'i{i}x')))
    for i in range(n_mark):
        rows.append(pt(f'{prefix}m{i % 5}', 100 + i, f'mark text number {i} ' + words(5, f'm{i}x'), MARK))
    return rows


def test_excluded_and_fix_rejected_dropped_and_counted(tmp_path):
    rows = varied(10, 10)
    rows[0]['excluded'] = True
    rows[1]['review'] = 'fix_rejected'
    rows[2]['review'] = 'fixed'
    rows[12]['review'] = 'unreviewed'
    res, train, _ = sft(tmp_path, rows)
    assert res['dropped_excluded'] == 1 and res['dropped_fix_rejected'] == 1
    assert res['n_interaction'] + res['removed_by_dedupe'] <= 18
    ids = {r['id'] for r in train if r['kind'] == 'interaction'}
    assert rows[0]['point_id'] not in ids and rows[1]['point_id'] not in ids
    assert res['per_action_counts'] == {'idle': 8, 'mark': 10} and res['idle_share'] == pytest.approx(8 / 18)
    assert len(ids) == 18 and rows[2]['point_id'] in ids and rows[12]['point_id'] in ids


def test_refuses_other_fingerprint(tmp_path):
    rows = varied(3, 3)
    rows[3]['contract_fingerprint'] = 'old'
    with pytest.raises(ValueError, match='fingerprint'):
        sft(tmp_path, rows)
    rows[3].pop('contract_fingerprint')
    with pytest.raises(ValueError, match='fingerprint'):
        sft(tmp_path, rows)


def test_idle_share_downsampled_never_drops_non_idle_and_no_upsample(tmp_path):
    res, train, _ = sft(tmp_path, varied(80, 20))
    inter = [r for r in train if r['kind'] == 'interaction']
    n_idle = sum(parse_action(r['messages'][-1]['content'])['action'] == 'idle' for r in inter)
    assert len(inter) - n_idle == 20  # every non-idle kept
    assert 0.45 <= n_idle / len(inter) <= 0.55
    assert res['per_action_counts']['mark'] == 20
    # too few idle: no upsampling
    res2, train2, _ = sft(tmp_path, varied(5, 20))
    assert res2['per_action_counts']['idle'] == 5 and res2['n_interaction'] == 25


def test_ratio_within_one_and_general_rows(tmp_path):
    res, train, _ = sft(tmp_path, varied(20, 20), ratio=2.0)
    assert abs(res['n_general'] - res['n_interaction'] / 2) <= 1
    gen = [r for r in train if r['kind'] == 'general']
    assert len(gen) == res['n_general'] and gen[0]['id'].startswith('general_')
    assert len(train) == res['n_interaction'] + res['n_general']
    assert res['tokens'] > 0 and res['est_train_cost_usd'] == pytest.approx(res['tokens'] * 2 * 1.177 / 1e6)


def test_long_doc_cap(tmp_path):
    rows = varied(30, 30)
    for i in range(20):  # long: well over 2000 tokens by chars/4
        rows.append(pt(f'L{i}', 0, words(1700, f'L{i}x'), MARK if i % 2 else IDLE))
    res, train, _ = sft(tmp_path, rows, long_doc_cap=0.15)
    assert res['long_doc_share'] <= 0.15 + 1e-9
    assert res['long_doc_share'] > 0  # some long kept


def test_every_assistant_message_parses_and_chat_shape(tmp_path):
    rows = varied(6, 6) + [pt('d', 0, words(8, 'd'), {'action': 'delegate', 'tool': 'search', 'args': {'query': 'capital of austria'}})]
    res, train, _ = sft(tmp_path, rows)
    for r in train:
        assert r['messages'][-1]['role'] == 'assistant'
        if r['kind'] == 'interaction':
            assert parse_action(r['messages'][-1]['content']) is not None
            assert r['messages'][0]['role'] == 'system' and r['tag'] == 'cat'


def test_dedupe_whole_session_in_sft_and_real_eval_rows(tmp_path):
    base = words(30)
    rows = varied(6, 6) + [pt('dup', 0, 'hi there'), pt('dup', 1, base.upper())]
    ev = [{'point_id': 'real1:0', 'session_id': 'real1', 'stream_text': stream(base), 'gold': MARK,
           'condition': {'session_kind': 'real'}, 'contract_fingerprint': FP, 'rules_hash': RH}]
    res, train, evalrows = sft(tmp_path, rows, ev)
    assert res['removed_by_dedupe'] == 2
    assert not any(r['id'].startswith('dup:') for r in train)
    real = [r for r in evalrows if r.get('session_kind') == 'real']
    assert len(real) == 1 and parse_action(real[0]['messages'][-1]['content']) == normalize_mark(MARK)
    assert real[0]['kind'] == 'interaction_eval' and real[0]['gold'] == normalize_mark(MARK)


def test_tags_and_synthetic_eval_split(tmp_path):
    rows = varied(8, 8)
    tags = {r['session_id']: {'category': 'plain', 'split': 'train', 'noise': {}} for r in rows}
    tags['sm0'] = {'category': 'mark_entity_name', 'split': 'train', 'noise': {}}
    tags['sm1'] = {'category': 'mark_filler', 'split': 'eval', 'noise': {}}
    (tmp_path / 'tags.json').write_text(json.dumps(tags))
    res, train, evalrows = sft(tmp_path, rows, tags_path=tmp_path / 'tags.json')
    assert any(r['tag'] == 'mark_entity_name' for r in train)
    assert all('tag' not in m for r in evalrows for m in r['messages'])
    assert not any(r['id'].startswith('sm1:') for r in train)
    held = [r for r in evalrows if r['id'].startswith('sm1:')]
    assert held and all(r['kind'] == 'interaction_eval' and r['session_kind'] == 'synthetic' for r in held)


def test_token_counter_injected(tmp_path):
    res, _, _ = sft(tmp_path, varied(4, 4), token_counter=lambda s: 1000)
    assert res['tokens'] >= res['n_interaction'] * 1000


# ---------- assert_coverage ----------

def good_report():
    cats = {c: {'scenarios': n, 'scenarios_with_points': n, 'points': 5,
                'actions': {'idle': 3, 'mark': 2}} for c, n in COVERAGE.items()}
    for c in ('lookup_need',):
        cats[c]['actions'] = {'delegate': 2, 'idle': 3}
    cats['lookup_ready_integrate']['actions'] = {'integrate': 2, 'idle': 3}
    cats['lookup_stale_skip']['actions'] = {'skip': 2, 'idle': 3}
    return {'quotas': dict(COVERAGE), 'by_category': cats, 'idle_share': 0.5, 'long_doc_share': 0.1,
            'n_interaction': 100, 'by_action': {'idle': 50, 'mark': 40, 'delegate': 6, 'integrate': 4},
            'followups': 10, 'multi_span_labels': 5, 'non_mark_non_idle': 10}


def test_assert_coverage_clean_and_flags():
    assert assert_coverage(good_report()) == []
    r = good_report()
    r['by_category']['lookup_ready_integrate']['actions'] = {'idle': 3}
    assert any('integrate' in f for f in assert_coverage(r))
    r = good_report()
    r['by_category']['mark_filler']['scenarios_with_points'] = 0
    assert any('mark_filler' in f for f in assert_coverage(r))
    r = good_report()
    r['by_category']['quoted_instruction']['actions'] = {'mark': 5}
    assert any('quoted_instruction' in f for f in assert_coverage(r))
    r = good_report()
    r['idle_share'] = 0.7
    assert any('idle' in f for f in assert_coverage(r))
    r = good_report()
    r['long_doc_share'] = 0.4
    assert any('long' in f for f in assert_coverage(r))


def test_assert_coverage_flags_followups_non_marks_and_multi_span():
    r = good_report()
    r['followups'] = 2
    assert any('follow-up' in f for f in assert_coverage(r))
    r = good_report()
    r.pop('followups')
    assert any('follow-up' in f for f in assert_coverage(r))
    r = good_report()
    r['by_action'] = {'idle': 50, 'mark': 50}
    r['non_mark_non_idle'] = 0
    assert any('non-mark' in f for f in assert_coverage(r))
    r = good_report()
    r['non_mark_non_idle'] = 4  # 4 of 50 non-idle is 8%
    assert any('non-mark' in f for f in assert_coverage(r))
    r = good_report()
    r['multi_span_labels'] = 0
    assert any('multi-span' in f for f in assert_coverage(r))


# ---------- counter ----------

def test_real_stream_counter_returns_none_when_unavailable(monkeypatch, capsys):
    def boom():
        raise OSError('no cache')
    monkeypatch.setattr(build, '_load_renderer', boom)
    assert real_stream_counter() is None
    assert 'chars/4' in capsys.readouterr().out


def test_real_stream_counter_subtracts_empty_prompt(monkeypatch, capsys):
    class R:
        def build_generation_prompt(self, messages, prefill=''):
            n = 10 + len(messages[-1]['content'].split())
            return type('MI', (), {'to_ints': lambda s: list(range(n))})()
    monkeypatch.setattr(build, '_load_renderer', lambda: R())
    c = real_stream_counter()
    assert c('a b c d') == 4 and c('') == 0
    assert 'tokenizer' in capsys.readouterr().out


# ---------- generate ----------

def scen(sid, cat, text, split='train', ins='underline every um'):
    return Scenario(id=sid, category=cat, text=text, instruction=ins, instruction_position='middle', split=split,
                    noise={'typos': 0.1})


def test_generate_end_to_end(tmp_path):
    scs = [scen('s1', 'mark_filler', 'please underline every um. so um this is a test of words here ok'),
           scen('s2', 'idle_plain_prose', 'a plain note about nothing in particular today friends', ins=None),
           scen('s3', 'mark_entity_name', 'underline names. met Maria Lopez today at the cafe on main street',
                split='eval')]
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(''.join(scenario_to_json(s) + '\n' for s in scs))
    seen = []

    def hook(round_file):
        rows = read(round_file)
        seen.extend(rows)
        out = tmp_path / (round_file.name + '.labels')
        write(out, [{'point_id': r['point_id'], 'action': IDLE} for r in rows])
        return out

    out_dir = tmp_path / 'out'
    p = generate(True, 3, out_dir, sp, hook, work_dir=tmp_path / 'work', token_counter=lambda s: len(s) // 4)
    assert p == out_dir / 'points.jsonl'
    pts = read(p)
    assert pts and all(r['contract_fingerprint'] == FP and r['excluded'] is False for r in pts)
    assert all(r['point_id'] == f"{r['session_id']}:{r['index']}" for r in pts)
    tags = json.loads((out_dir / 'scenario_tags.json').read_text())
    assert tags['s1'] == {'category': 'mark_filler', 'split': 'train', 'noise': {'typos': 0.1}}
    blob = p.read_text() + ''.join(r['stream_text'] for r in seen)
    assert 'mark_filler' not in blob and 'idle_plain_prose' not in blob
    assert set(pts[0]) >= {'session_id', 'index', 'stream_text', 'action', 'point_id'}
    rep = json.loads((out_dir / 'report.json').read_text())
    assert rep['n_points'] == len(pts) and rep['quotas'] == COVERAGE
    assert rep['by_category']['mark_filler']['scenarios_with_points'] == 1
    assert rep['by_action']['idle'] == len(pts) and rep['excluded'] == 0
    assert sum(rep['points_per_session'].values()) == len(pts)
    assert {'by_trigger', 'token_lengths', 'dropped_reasons', 'idle_share', 'long_doc_share'} <= set(rep)


def test_generate_marks_dropped_points_excluded(tmp_path):
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(scenario_to_json(scen('s1', 'mark_filler', 'please underline every um. so um this is a test of words here ok')) + '\n')

    def hook(round_file):  # always an invalid mark: two attempts, then dropped
        rows = read(round_file)
        out = tmp_path / (round_file.name + '.labels')
        write(out, [{'point_id': r['point_id'], 'action': {'action': 'mark', 'kind': 'filler', 'span': 'NOTTHERE', 'style': 'underline'}}
                    for r in rows])
        return out

    p = generate(True, 1, tmp_path / 'o', sp, hook, work_dir=tmp_path / 'w', token_counter=lambda s: len(s) // 4)
    pts = read(p)
    assert pts and all(r['excluded'] for r in pts)
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['excluded'] == len(pts) and rep['dropped_reasons']['failed-checks'] == len(pts)


# ---------- review fixes ----------

def test_tags_required_and_unknown_session_refused(tmp_path):
    rows = varied(3, 3)
    with pytest.raises(TypeError):
        build_sft(write(tmp_path / 'p.jsonl', rows), None, tmp_path / 't', tmp_path / 'e', general_loader=fake_general)
    (tmp_path / 'tags.json').write_text(json.dumps({'si0': {'category': 'c', 'split': 'train', 'noise': {}}}))
    with pytest.raises(ValueError, match='no entry'):
        sft(tmp_path, rows, tags_path=tmp_path / 'tags.json')


def test_eval_dedupe_uses_rejected_eval_rows(tmp_path):
    base = words(30)
    rows = varied(6, 6) + [pt('dup', 0, base + ' extra')]
    ev = [{'point_id': 'r:0', 'session_id': 'r', 'stream_text': stream(base), 'gold': MARK,
           'review': 'fix_rejected', 'contract_fingerprint': FP, 'rules_hash': RH}]
    res, train, evalrows = sft(tmp_path, rows, ev)
    assert res['removed_by_dedupe'] == 1 and not any(r['id'].startswith('dup:') for r in train)
    assert not [r for r in evalrows if r.get('session_kind') == 'real']  # rejected row is not an eval row


def test_general_shortfall_and_warnings(tmp_path, capsys):
    res, _, _ = sft(tmp_path, varied(10, 10), eval_rows=[], general_loader=lambda n, seed: fake_general(3, seed))
    assert res['n_general'] == 3 and res['general_shortfall'] == 7
    assert 'short by 7' in capsys.readouterr().err
    assert res['warnings'] == []


def test_empty_idle_only_and_long_only_pools(tmp_path):
    res, train, _ = sft(tmp_path, [])
    assert res['n_interaction'] == 0 and res['n_general'] == 0 and train == [] and res['warnings']
    res, _, _ = sft(tmp_path, varied(8, 0))
    assert res['n_interaction'] == 8 and res['idle_share'] == 1.0
    assert any('idle share' in w for w in res['warnings'])
    long_rows = [pt(f'L{i}', 0, words(1700, f'L{i}x'), MARK) for i in range(5)]
    res, _, _ = sft(tmp_path, long_rows, long_doc_cap=0.15)
    assert res['long_doc_share'] <= 0.15 and res['warnings']


def gen_setup(tmp_path):
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(scenario_to_json(scen('s1', 'mark_filler', 'please underline every um. so um this is a test of words here ok')) + '\n')
    return sp


def idle_hook(tmp_path):
    def hook(round_file):
        rows = read(round_file)
        out = tmp_path / 'work' / (round_file.name + '.labels')
        return write(out, [{'point_id': r['point_id'], 'action': IDLE} for r in rows])
    return hook


def test_generate_refuses_rerun_and_overwrite_clears_stale_labels(tmp_path):
    sp = gen_setup(tmp_path)
    out, work = tmp_path / 'o', tmp_path / 'work'
    generate(True, 1, out, sp, idle_hook(tmp_path), work_dir=work, token_counter=lambda s: len(s) // 4)
    with pytest.raises(FileExistsError, match='overwrite'):
        generate(True, 1, out, sp, idle_hook(tmp_path), work_dir=work)
    keep = out / 'notes.txt'
    keep.write_text('x')
    stale = work / 'round_001.jsonl.labels.jsonl'  # what the file hook would pick up
    stale.write_text('stale')
    called = []

    def hook(round_file):
        called.append(round_file)
        assert not (work / 'round_001.jsonl.labels.jsonl').exists()  # old labels are gone
        return idle_hook(tmp_path)(round_file)

    generate(True, 1, out, sp, hook, work_dir=work, token_counter=lambda s: len(s) // 4, overwrite=True)
    assert called and keep.exists() and not stale.exists()


# ---------- canonical v2 labels and prompt version ----------

def test_sft_writes_legacy_span_gold_as_canonical_v2_and_uses_v2_prompt(tmp_path):
    from app.schema import SYSTEM_PROMPT_V2
    legacy = {'action': 'mark', 'kind': 'filler', 'span': 'x', 'style': 'highlight'}
    rows = varied(0, 6)
    for r in rows:
        r['action'] = legacy
    res, train, ev = sft(tmp_path, rows)
    marks = [r for r in train if r['kind'] == 'interaction']
    assert marks
    for r in marks:
        assert r['messages'][-1]['content'] == '{"action": "mark", "kind": "filler", "spans": ["x"], "style": "highlight"}'
        assert r['messages'][0] == {'role': 'system', 'content': SYSTEM_PROMPT_V2}


def test_sft_refuses_any_prompt_version_but_v2(tmp_path):
    # final review 15: a v1 prompt over v2-rendered streams and v2 targets is a footgun, so it is refused
    rows = varied(0, 6)
    for version in ('v1', 'v9'):
        with pytest.raises(ValueError, match='v2'):
            sft(tmp_path, rows, prompt_version=version)
    with pytest.raises(SystemExit):
        build.main(['sft', '--points', 'p', '--out-train', 't', '--out-eval', 'e', '--tags', 'g',
                    '--prompt-version', 'v1'])


def test_sft_eval_rows_carry_canonical_gold(tmp_path):
    legacy = {'action': 'mark', 'kind': 'filler', 'span': 'x', 'style': 'highlight'}
    rows = varied(0, 4)
    for r in rows:
        r['action'] = legacy
    ev_rows = [{**pt('real', 0, 'um here'), 'gold': legacy, 'action': legacy}]
    _, _, ev = sft(tmp_path, rows, ev_rows)
    real = [e for e in ev if e['session_kind'] == 'real'][0]
    assert real['gold'] == {'action': 'mark', 'kind': 'filler', 'spans': ['x'], 'style': 'highlight'}
    assert json.loads(real['messages'][-1]['content']) == real['gold']


# ---------- Task 5: follow-ups, profile, report counts ----------

def _scenario_file(tmp_path, text='please underline every um. so um this is a test of words here ok um'):
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(scenario_to_json(scen('s1', 'mark_filler', text)) + '\n')
    return sp


def _marking_hook(tmp_path, seen=None):
    """A fake labeler: marks the first not yet marked 'um' with a legacy single `span`, else idle."""
    def hook(round_file):
        rows = read(round_file)
        if seen is not None:
            seen.extend(rows)
        out = []
        for r in rows:
            text = r['stream_text']
            marked = text.count('"um"')
            current = text.split('<current_text>')[1].split('</current_text>')[0]
            act = ({'action': 'mark', 'kind': 'filler', 'span': 'um', 'style': 'highlight'}
                   if current.count('um') > marked else IDLE)
            out.append({'point_id': r['point_id'], 'action': act})
        return write(tmp_path / (round_file.name + '.labels'), out)
    return hook


def test_generate_records_followups_and_v2_prior_lines_for_a_legacy_span_answer(tmp_path):
    seen = []
    p = generate(True, 2, tmp_path / 'o', _scenario_file(tmp_path), _marking_hook(tmp_path, seen),
                 work_dir=tmp_path / 'w', token_counter=lambda s: len(s) // 4)
    pts = read(p)
    follow = [r for r in pts if r['trigger'] == 'followup']
    assert follow and all('"spans": ["um"]' in r['stream_text'] for r in follow)
    assert not any('"span":' in r['stream_text'] for r in pts)
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['followups'] == len(follow) and rep['by_trigger']['followup'] == len(follow)
    assert rep['non_mark_non_idle'] == 0 and rep['multi_span_labels'] == 0


def test_report_counts_multi_span_labels(tmp_path):
    def hook(round_file):
        rows = read(round_file)
        out = []
        for r in rows:
            current = r['stream_text'].split('<current_text>')[1]
            two = 'um um' in current and '<assistant_action' not in r['stream_text']
            out.append({'point_id': r['point_id'], 'action':
                        {'action': 'mark', 'kind': 'filler', 'spans': ['um', 'um'], 'style': 'highlight'} if two else IDLE})
        return write(tmp_path / (round_file.name + '.labels'), out)
    generate(True, 2, tmp_path / 'o', _scenario_file(tmp_path, 'um um please underline every um ok'), hook,
             work_dir=tmp_path / 'w', token_counter=lambda s: len(s) // 4, ask_rates=build.AskRates.everything())
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['multi_span_labels'] == 1 and rep['non_mark_non_idle'] == 0


def test_generate_uses_the_calibrated_profile_when_traces_exist_and_records_it(tmp_path, monkeypatch, trace_small):
    from app.synth.typing_sim import calibrated_profile
    traces = tmp_path / 'traces'
    traces.mkdir()
    (traces / 't.json').write_text(trace_small.read_text())
    monkeypatch.setattr(build, 'TRACE_DIR', traces)
    want = calibrated_profile(traces)
    generate(True, 2, tmp_path / 'o', _scenario_file(tmp_path), _marking_hook(tmp_path), work_dir=tmp_path / 'w',
             token_counter=lambda s: len(s) // 4)
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['profile']['source'] == 'calibrated' and rep['profile']['wpm'] == want.wpm


def test_generate_without_traces_or_with_default_pinned_records_the_default(tmp_path, capsys):
    from dataclasses import asdict
    from app.synth.typing_sim import DEFAULT_PROFILE
    generate(True, 2, tmp_path / 'o', _scenario_file(tmp_path), _marking_hook(tmp_path), work_dir=tmp_path / 'w',
             token_counter=lambda s: len(s) // 4)
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['profile'] == {'source': 'default', **json.loads(json.dumps(asdict(DEFAULT_PROFILE)))}
    assert 'default profile' in capsys.readouterr().out


def test_cli_profile_flag(tmp_path, monkeypatch):
    seen = {}

    def fake_generate(pilot, seed, out_dir, scenarios, hook, work_dir, **kw):
        seen.update(kw)
        out_dir.mkdir(parents=True)
        (out_dir / 'report.json').write_text(json.dumps({'n_points': 0}))
        (out_dir / 'scenario_tags.json').write_text('{}')
        return out_dir / 'points.jsonl'

    monkeypatch.setattr(build, 'generate', fake_generate)
    monkeypatch.setattr(build, 'assert_coverage', lambda report, tags: [])
    base = ['generate', '--scenarios', str(tmp_path / 's'), '--out-dir']
    build.main(base + [str(tmp_path / 'a')])
    assert seen['profile'] is None  # calibrated is the default
    build.main(base + [str(tmp_path / 'b'), '--profile', 'default'])
    from app.synth.typing_sim import DEFAULT_PROFILE
    assert seen['profile'] == DEFAULT_PROFILE
    with pytest.raises(SystemExit):
        build.main(base + [str(tmp_path / 'c'), '--profile', 'bogus'])


# ---------- final review: canonical training targets (I1) ----------

def test_sft_targets_are_canonical_for_scrambled_and_extra_key_gold(tmp_path):
    rows = varied(2, 2)
    rows.append(pt('d', 0, words(8, 'd'), {'args': {'query': 'capital of austria'}, 'tool': 'lookup', 'action': 'delegate'}))
    rows.append(pt('k', 0, words(8, 'k'), {'reason': 'x', 'source': 'lookup_0', 'action': 'skip'}))
    rows.append(pt('m', 0, words(8, 'm'), {'style': 'highlight', 'spans': ['m1'], 'kind': 'word', 'action': 'mark', 'z': 1}))
    _, train, _ = sft(tmp_path, rows)
    got = {r['id']: r['messages'][-1]['content'] for r in train if r['kind'] == 'interaction'}
    assert got['d:0'] == '{"action": "delegate", "tool": "lookup", "args": {"query": "capital of austria"}}'
    assert got['k:0'] == '{"action": "skip", "reason": "x"}'
    assert got['m:0'] == '{"action": "mark", "kind": "word", "spans": ["m1"], "style": "highlight"}'


# ---------- final review: teacher rules hash (I6) ----------

def test_rules_hash_is_the_sha256_prefix_of_the_rules():
    import hashlib
    from app.synth.labeler import TEACHER_RULES
    assert RH == hashlib.sha256(TEACHER_RULES.encode()).hexdigest()[:16]


def test_generate_stamps_the_rules_hash(tmp_path):
    p = generate(True, 1, tmp_path / 'o', gen_setup(tmp_path), idle_hook(tmp_path), work_dir=tmp_path / 'work',
                 token_counter=lambda s: len(s) // 4)
    assert read(p) and all(r['rules_hash'] == RH for r in read(p))


def test_sft_refuses_mixed_or_missing_rules_hashes_unless_allowed(tmp_path):
    rows = varied(4, 4)
    res, _, _ = sft(tmp_path, rows)
    assert res['rules_hash'] == RH and res['rules_hashes'] == {RH: len(rows)}
    rows[2]['rules_hash'] = 'old-rules'
    with pytest.raises(ValueError, match='rules'):
        sft(tmp_path, rows)
    res, _, _ = sft(tmp_path, rows, allow_mixed_rules=True)
    assert res['rules_hash'] is None and res['rules_hashes'] == {RH: len(rows) - 1, 'old-rules': 1}
    rows[2].pop('rules_hash')
    with pytest.raises(ValueError, match='rules'):
        sft(tmp_path, rows)
    ev = [{**pt('real', 0, 'um here'), 'gold': IDLE, 'rules_hash': 'other'}]
    with pytest.raises(ValueError, match='rules'):
        sft(tmp_path, varied(4, 4), ev)


def test_sft_outputs_carry_the_rules_hash(tmp_path):
    _, train, _ = sft(tmp_path, varied(3, 3))
    assert all(r['rules_hash'] == RH for r in train if r['kind'] == 'interaction')


# ---------- final review: resumable generate (I7) ----------

class Killed(Exception):
    pass


def two_scenarios(tmp_path):
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(scenario_to_json(scen('s1', 'mark_filler', 'please underline every um. so um this is a test of words here ok um'))
                  + '\n' + scenario_to_json(scen('s2', 'idle_plain_prose', 'a plain note about nothing in particular today', ins=None))
                  + '\n')
    return sp


def gen(tmp_path, sp, hook, out, work, **kw):
    return generate(True, 2, tmp_path / out, sp, hook, work_dir=tmp_path / work, token_counter=lambda s: len(s) // 4,
                    ask_rates=build.AskRates.everything(), **kw)


def dying_after(hook, n):
    calls = []

    def h(round_file):
        if len(calls) == n:
            raise Killed
        calls.append(round_file.name)
        return hook(round_file)
    return h


def test_generate_kill_and_resume_equals_an_uninterrupted_run(tmp_path):
    sp = two_scenarios(tmp_path)
    hook = _marking_hook(tmp_path)
    full = gen(tmp_path, sp, hook, 'a', 'wa')
    with pytest.raises(Killed):
        gen(tmp_path, sp, dying_after(hook, 3), 'b', 'wb')
    with pytest.raises(FileExistsError):  # refusal without --resume/--overwrite stays
        gen(tmp_path, sp, hook, 'b', 'wb')
    asked = []
    resumed = gen(tmp_path, sp, lambda f: asked.append(f.name) or hook(f), 'b', 'wb', resume=True)
    assert read(full) == read(resumed)
    assert (tmp_path / 'wa' / 'answers.jsonl').read_text() == (tmp_path / 'wb' / 'answers.jsonl').read_text()
    assert asked[0] == 'round_005.jsonl'  # round 4 was written but never answered; rounds 1-3 replay locally
    rep = json.loads((tmp_path / 'a' / 'report.json').read_text())
    assert len(asked) == rep['labeling']['rounds'] - 3


def test_resume_refuses_a_stream_hash_mismatch_naming_session_and_index(tmp_path):
    sp = two_scenarios(tmp_path)
    hook = _marking_hook(tmp_path)
    with pytest.raises(Killed):
        gen(tmp_path, sp, dying_after(hook, 2), 'b', 'wb')
    log = tmp_path / 'wb' / 'answers.jsonl'
    rows = read(log)
    rows[0]['stream_sha'] = '0' * 64
    write(log, rows)
    with pytest.raises(ValueError, match=f"{rows[0]['session_id']}.*index {rows[0]['index']}"):
        gen(tmp_path, sp, hook, 'b', 'wb', resume=True)


def test_overwrite_with_a_bad_scenarios_file_deletes_nothing(tmp_path):
    sp = gen_setup(tmp_path)
    out, work = tmp_path / 'o', tmp_path / 'work'
    generate(True, 1, out, sp, idle_hook(tmp_path), work_dir=work, token_counter=lambda s: len(s) // 4)
    before = sorted(p.name for p in list(out.iterdir()) + list(work.iterdir()))
    bad = tmp_path / 'bad.jsonl'
    bad.write_text('{"category": "nope", "text": "x"}\nnot json\n')
    with pytest.raises(ValueError, match='no valid scenarios'):
        generate(True, 1, out, bad, idle_hook(tmp_path), work_dir=work, overwrite=True)
    with pytest.raises(FileNotFoundError):
        generate(True, 1, out, tmp_path / 'missing.jsonl', idle_hook(tmp_path), work_dir=work, overwrite=True)
    assert sorted(p.name for p in list(out.iterdir()) + list(work.iterdir())) == before
    with pytest.raises(ValueError, match='resume'):
        generate(True, 1, out, sp, idle_hook(tmp_path), work_dir=work, overwrite=True, resume=True)


# ---------- final review: eval split assigned in generate (17) ----------

def _split_scenarios(tmp_path, eval_one=False, n=12):
    sp = tmp_path / 'scenarios.jsonl'
    sp.write_text(''.join(scenario_to_json(scen(f'p{i}', 'idle_plain_prose', f'a plain note number {i} about the day',
                                               ins=None, split='eval' if eval_one and i == 0 else 'train')) + '\n'
                          for i in range(n)))
    return sp


def test_generate_assigns_the_eval_split_when_none_is_marked_and_reports_counts(tmp_path):
    from app.synth.scenarios import assign_splits, import_scenarios
    sp = _split_scenarios(tmp_path)
    generate(True, 0, tmp_path / 'o', sp, idle_hook(tmp_path), work_dir=tmp_path / 'work',
             token_counter=lambda s: len(s) // 4)
    tags = json.loads((tmp_path / 'o' / 'scenario_tags.json').read_text())
    want = {s.id: s.split for s in assign_splits(import_scenarios(sp)[0], 0.15, seed=0)}
    assert {k: v['split'] for k, v in tags.items()} == want and 'eval' in want.values()
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['splits'] == {'train': list(want.values()).count('train'), 'eval': list(want.values()).count('eval'),
                             'assigned': True, 'eval_fraction': 0.15}


def test_generate_keeps_marked_splits_and_eval_fraction_zero_disables(tmp_path):
    generate(True, 0, tmp_path / 'o', _split_scenarios(tmp_path, eval_one=True), idle_hook(tmp_path),
             work_dir=tmp_path / 'work', token_counter=lambda s: len(s) // 4)
    rep = json.loads((tmp_path / 'o' / 'report.json').read_text())
    assert rep['splits'] == {'train': 11, 'eval': 1, 'assigned': False, 'eval_fraction': 0.15}
    generate(True, 0, tmp_path / 'o2', _split_scenarios(tmp_path), idle_hook(tmp_path),
             work_dir=tmp_path / 'work2', token_counter=lambda s: len(s) // 4, eval_fraction=0)
    rep = json.loads((tmp_path / 'o2' / 'report.json').read_text())
    assert rep['splits'] == {'train': 12, 'eval': 0, 'assigned': False, 'eval_fraction': 0}


# ---------- final review: paste_document is pasted (13) ----------

PASTED = 'Dear team,\nthe quarterly numbers are in and they look fine.\nRegards, Ana\n'


def paste_scen(text, ins, pos):
    return Scenario(id='p', category='paste_document', text=text, instruction=ins, instruction_position=pos)


def test_paste_document_pastes_the_text_before_the_instruction_then_types_the_rest():
    from app.synth.typing_sim import DEFAULT_PROFILE
    text = PASTED + 'please underline every number. thanks'
    ks = build.scenario_keystrokes(paste_scen(text, 'please underline every number.', 'late'), DEFAULT_PROFILE,
                                   random.Random(0))
    assert ks[0][1] == PASTED and ks[-1][1] == text  # the first keystroke state is the pasted block
    assert all(s.startswith(PASTED) for _, s in ks) and len(ks) > 10  # the rest is typed after it
    assert all(b > a for (a, _), (b, _) in zip(ks, ks[1:]))


def test_paste_document_with_the_instruction_first_types_it_then_pastes_the_rest():
    from app.synth.typing_sim import DEFAULT_PROFILE
    ins = 'underline every number:'
    text = ins + '\n' + PASTED
    ks = build.scenario_keystrokes(paste_scen(text, ins, 'start'), DEFAULT_PROFILE, random.Random(0))
    assert ks[-1][1] == text and ks[-2][1] == ins  # typed through the end of the instruction, then one paste
    assert all(len(s) <= len(ins) for _, s in ks[:-1])  # only the instruction is typed before the paste
    assert ks[-1][0] > ks[-2][0]


def test_paste_document_without_an_instruction_is_one_paste_and_other_categories_are_typed():
    from app.synth.typing_sim import DEFAULT_PROFILE, simulate_keystrokes
    ks = build.scenario_keystrokes(paste_scen(PASTED, None, 'none'), DEFAULT_PROFILE, random.Random(0))
    assert [s for _, s in ks] == [PASTED]
    plain = Scenario(id='q', category='idle_plain_prose', text=PASTED, instruction=None, instruction_position='none')
    assert build.scenario_keystrokes(plain, DEFAULT_PROFILE, random.Random(5)) == \
        simulate_keystrokes(PASTED, DEFAULT_PROFILE, random.Random(5))


# ---------- final review: follow-up idles survive the idle trim (12), dedupe warning (18) ----------

def test_idle_trim_keeps_every_followup_idle_and_counts_them_in_the_share(tmp_path):
    rows = varied(30, 20)
    rows += [pt(f'sf{i}', 200 + i, f'follow text number {i} ' + words(5, f'f{i}x'), trigger='followup') for i in range(10)]
    res, train, _ = sft(tmp_path, rows, eval_rows=[])
    ids = {r['id'] for r in train if r['kind'] == 'interaction'}
    assert all(f'sf{i}:{200 + i}' in ids for i in range(10))
    assert res['per_action_counts'] == {'idle': 20, 'mark': 20}  # idle share 50% with the follow-ups included


def test_idle_trim_keeps_followups_even_above_the_target(tmp_path):
    rows = varied(5, 4) + [pt(f'sf{i}', 200 + i, f'follow text {i} ' + words(5, f'f{i}x'), trigger='followup')
                           for i in range(6)]
    res, train, _ = sft(tmp_path, rows, eval_rows=[])
    assert res['per_action_counts'] == {'idle': 6, 'mark': 4}


def test_sft_without_a_real_trace_eval_warns_that_dedupe_was_skipped(tmp_path, capsys):
    res, _, _ = sft(tmp_path, varied(5, 5))
    assert res['warnings'] == ['no real-trace eval given, dedupe skipped']
    assert 'no real-trace eval given, dedupe skipped' in capsys.readouterr().err
    res, _, _ = sft(tmp_path, varied(5, 5), eval_rows=[])
    assert res['warnings'] == []


def test_sft_drops_and_counts_review_conflicts(tmp_path):
    rows = varied(5, 5)
    rows[6]['review'] = 'conflict'
    res, train, _ = sft(tmp_path, rows, eval_rows=[])
    assert res['dropped_conflict'] == 1 and rows[6]['point_id'] not in {r['id'] for r in train}
