import json

import pytest

from app.synth import scenarios as sc
from app.synth.points import ToolScript
from app.synth.scenarios import (COVERAGE, Scenario, export_scenario_requests, import_scenarios,
                                 scaled, validate_scenario, write_scenarios)

EXPECTED = (
    [f'mark_entity_{k}' for k in ('date', 'name', 'amount', 'place', 'time')]
    + ['mark_open_noun', 'mark_literal_words', 'mark_filler', 'mark_hedge', 'mark_sweep_missed',
       'mark_lookalike_negative', 'quoted_instruction', 'instruction_withdrawn',
       'incomplete_entity_negative', 'self_directed_question', 'addressed_question_respond',
       'lookup_need', 'lookup_pending_no_duplicate', 'lookup_ready_integrate', 'lookup_stale_skip',
       'lookup_failed', 'lookup_paraphrased_integrate', 'idle_plain_prose', 'idle_long_document',
       'noise_typos_revisions', 'paste_document', 'mark_multi_target_pause', 'mark_leftover_followup']
)


def mk(**kw):
    base = dict(id='x1', category='mark_filler', text='so um underline the fillers, um yeah',
                instruction='underline the fillers', instruction_position='middle', tools=[],
                noise={}, split='train')
    base.update(kw)
    return Scenario(**base)


def test_coverage_has_every_category_and_pilot_size():
    assert set(COVERAGE) == set(EXPECTED)
    assert 65 <= sum(COVERAGE.values()) <= 80
    assert all(v >= 1 for v in COVERAGE.values())
    assert COVERAGE['idle_long_document'] <= 0.15 * sum(COVERAGE.values())


def test_scaled_multiplies_and_keeps_long_doc_cap():
    big = scaled(10)
    total = sum(big.values())
    assert 600 <= total <= 800
    assert big['idle_long_document'] <= 0.15 * total
    assert set(big) == set(COVERAGE)


def test_valid_scenario_has_no_problems():
    assert validate_scenario(mk()) == []


def test_mark_category_requires_instruction():
    assert validate_scenario(mk(instruction=None, instruction_position='none'))


def test_empty_text_flagged():
    assert validate_scenario(mk(text='  '))


def test_withdrawn_requires_withdrawal_after_instruction():
    s = mk(category='instruction_withdrawn', text='please underline the dates. we met on 3 May and 4 June',
           instruction='underline the dates')
    assert validate_scenario(s)
    ok = mk(category='instruction_withdrawn',
            text='please underline the dates. we met on 3 May. actually never mind, stop underlining',
            instruction='underline the dates')
    assert validate_scenario(ok) == []
    before = mk(category='instruction_withdrawn',
                text='never mind that. please underline the dates. we met on 3 May',
                instruction='underline the dates')
    assert validate_scenario(before)


def test_quoted_instruction_must_be_in_quotes():
    bad = mk(category='quoted_instruction', text='he said underline the names to me',
             instruction='underline the names')
    assert validate_scenario(bad)
    good = mk(category='quoted_instruction', text='the sign said "underline the names" in red',
              instruction='underline the names')
    assert validate_scenario(good) == []
    curly = mk(category='quoted_instruction', text='the sign said “underline the names” in red',
               instruction='underline the names')
    assert validate_scenario(curly) == []


def test_lookup_requires_tools():
    s = mk(category='lookup_need', text='what is the capital of peru', instruction=None,
           instruction_position='none')
    assert validate_scenario(s)
    s.tools = [ToolScript('capital of peru', 'Lima')]
    assert validate_scenario(s) == []


def test_bad_enums_flagged():
    assert validate_scenario(mk(split='dev'))
    assert validate_scenario(mk(instruction_position='sideways'))
    assert validate_scenario(mk(category='nonsense'))


def _line(**kw):
    d = dict(id='a', category='mark_filler', text='um underline the fillers um',
             instruction='underline the fillers', instruction_position='start', tools=[], noise={},
             split='train')
    d.update(kw)
    return json.dumps(d)


def test_import_two_valid_one_invalid(tmp_path):
    p = tmp_path / 'ans.jsonl'
    p.write_text('\n'.join([
        _line(id='a'),
        _line(id='b', category='lookup_need', instruction=None, instruction_position='none',
              text='capital of peru?', tools=[{'trigger_query_contains': 'peru', 'result_text': 'Lima'}]),
        _line(id='c', text=''),
    ]) + '\n')
    good, bad = import_scenarios(p)
    assert [s.id for s in good] == ['a', 'b']
    assert isinstance(good[1].tools[0], ToolScript)
    assert len(bad) == 1 and 'line 3' in bad[0]


def test_import_handles_garbage_lines(tmp_path):
    p = tmp_path / 'ans.jsonl'
    p.write_text('not json\n\n[1,2]\n' + _line() + '\n')
    good, bad = import_scenarios(p)
    assert len(good) == 1 and len(bad) == 2


def test_export_one_file_per_category_with_inventory(tmp_path):
    paths = export_scenario_requests(tmp_path, scale=1.0, seed=3)
    assert len(paths) == len(COVERAGE)
    by = {p.stem: json.loads(p.read_text().splitlines()[0]) for p in paths}
    assert set(by) == set(COVERAGE)
    for cat, row in by.items():
        assert row['n'] == COVERAGE[cat] and row['category'] == cat
    for word in ('umm', 'erm', 'you know', 'I mean', 'basically'):
        assert word in by['mark_filler']['prompt']
    for word in ('I think', 'perhaps', 'sort of', 'kind of'):
        assert word in by['mark_hedge']['prompt']
    assert 'trigger_query_contains' in by['lookup_need']['prompt']
    assert 'quotation marks' in by['quoted_instruction']['prompt']
    assert 'withdraw' in by['instruction_withdrawn']['prompt']
    assert 'JSON' in by['mark_filler']['prompt']


def test_export_deterministic_for_seed(tmp_path):
    a = export_scenario_requests(tmp_path / 'a', 1.0, 5)
    b = export_scenario_requests(tmp_path / 'b', 1.0, 5)
    assert [p.read_text() for p in a] == [p.read_text() for p in b]


def test_write_scenarios_matches_import(tmp_path):
    answer = '\n'.join([_line(id='a'), _line(id='b', text='')])

    class FakeTeacher:
        def complete(self, system, user, max_tokens, cache_system=True):
            self.user = user
            return answer

    t = FakeTeacher()
    got = write_scenarios(t, 'mark_filler', 2, seed=1)
    p = tmp_path / 'a.jsonl'
    p.write_text(answer)
    good, _ = import_scenarios(p)
    assert got == good
    assert 'umm' in t.user


def test_cli_export_and_import(tmp_path, capsys):
    out = tmp_path / 'req'
    assert sc.main(['export', '--pilot', '--out', str(out)]) == 0
    assert len(list(out.glob('*.jsonl'))) == len(COVERAGE)
    p = tmp_path / 'ans.jsonl'
    p.write_text(_line() + '\n')
    assert sc.main(['import', str(p)]) == 0
    assert '1 valid' in capsys.readouterr().out


def test_export_splits_large_categories(tmp_path):
    paths = export_scenario_requests(tmp_path, scale=10, seed=1)
    rows = [json.loads(p.read_text().splitlines()[0]) for p in paths]
    assert all(r['n'] <= 25 for r in rows)
    totals = {}
    for r in rows:
        totals[r['category']] = totals.get(r['category'], 0) + r['n']
    assert totals == scaled(10)
    names = [p.name for p in paths]
    assert len(names) == len(set(names))
    assert any('part01' in n for n in names)
    assert len({r['prompt'] for r in rows if r['category'] == 'idle_long_document'}) == len(
        [r for r in rows if r['category'] == 'idle_long_document'])


def test_prompt_position_none_for_instructionless_categories():
    for cat in ('idle_plain_prose', 'idle_long_document', 'self_directed_question'):
        prompt = sc.build_writer_prompt(cat, 3, 1)
        assert 'instruction position: none' in prompt
        assert 'instruction position: start' not in prompt


def test_no_instruction_scenario_with_position_is_not_rejected(tmp_path):
    p = tmp_path / 'a.jsonl'
    p.write_text(_line(category='idle_plain_prose', instruction=None, instruction_position='middle',
                       text='just some plain prose') + '\n')
    good, bad = import_scenarios(p)
    assert len(good) == 1 and not bad and good[0].instruction_position == 'none'


def test_lookup_prompts_are_category_specific():
    P = sc.build_writer_prompt
    assert '"status": "lookup_failed"' in P('lookup_failed', 2, 1)
    assert '"status": "lookup_ready"' not in P('lookup_failed', 2, 1)
    for cat in ('lookup_pending_no_duplicate', 'lookup_stale_skip'):
        assert '"delay_s": 12' in P(cat, 2, 1)
    assert '"delay_s": 2' in P('lookup_ready_integrate', 2, 1)
    assert 'worded differently' in P('lookup_paraphrased_integrate', 2, 1)
    assert 'lookup_ready' in P('lookup_need', 2, 1)


def test_validator_folds_curly_apostrophes():
    s = mk(text='ok. don\u2019t forget to underline the names, thanks', instruction="don't forget to underline the names")
    assert validate_scenario(s) == []


def test_coverage_reweight():
    ents = [COVERAGE[f'mark_entity_{k}'] for k in ('date', 'name', 'amount', 'place', 'time')]
    assert sum(ents) <= 8 and all(n <= 2 for n in ents)
    lookups = [n for c, n in COVERAGE.items() if c.startswith('lookup_')]
    assert all(n >= 3 for n in lookups) and sum(lookups) >= 20
    assert COVERAGE['addressed_question_respond'] >= 4
    assert COVERAGE['mark_multi_target_pause'] >= 3 and COVERAGE['mark_leftover_followup'] >= 3
    for cat in ('mark_open_noun', 'mark_literal_words', 'mark_filler', 'mark_hedge', 'mark_sweep_missed',
                'mark_lookalike_negative'):
        assert COVERAGE[cat] == 3


def test_new_mark_categories_need_instructions_and_have_writer_prompts():
    for cat in ('mark_multi_target_pause', 'mark_leftover_followup'):
        assert validate_scenario(mk(category=cat, instruction=None, instruction_position='none')) == ['instruction missing']
        assert validate_scenario(mk(category=cat)) == []
        prompt = sc.build_writer_prompt(cat, 3, 1)
        assert f'"{cat}"' in prompt and 'JSON lines only' in prompt and 'verbatim' in prompt
    multi = sc.build_writer_prompt('mark_multi_target_pause', 3, 1)
    assert '3 to 8' in multi and 'BEFORE' in multi and 'pause' in multi
    left = sc.build_writer_prompt('mark_leftover_followup', 3, 1)
    assert 'easy to miss' in left and 'repeated' in left


def test_stale_and_failed_lookup_prompts_make_the_lookup_clearly_warranted():
    P = sc.build_writer_prompt
    stale = P('lookup_stale_skip', 2, 1)
    assert 'delay_s": 12' in stale and '12 to 15' in stale
    assert 'complete direct question' in stale and "I need to find out" in stale and 'BEFORE' in stale
    failed = P('lookup_failed', 2, 1)
    assert 'complete direct question' in failed and "I need to find out" in failed and 'BEFORE' in failed
    assert '"status": "lookup_failed"' in failed


# ---------- final review: deterministic eval split (17) ----------

def _many(n=200):
    from app.synth.scenarios import Scenario
    cats = ['mark_filler', 'idle_long_document', 'lookup_need']
    return [Scenario(id=f'sc-{i}', category=cats[i % 3], text='t', instruction=None, instruction_position='none')
            for i in range(n)]


def test_assign_splits_is_deterministic_and_near_the_fraction():
    from app.synth.scenarios import assign_splits
    a, b = assign_splits(_many(), 0.15, seed=0), assign_splits(_many(), 0.15, seed=0)
    assert [s.split for s in a] == [s.split for s in b]
    assert [s.split for s in a] != [s.split for s in assign_splits(_many(), 0.15, seed=1)]
    eligible = [s for s in a if s.category != 'idle_long_document']
    assert 0.08 <= sum(s.split == 'eval' for s in eligible) / len(eligible) <= 0.22
    # the hash of one id decides, so the order of the list does not matter
    assert {s.id: s.split for s in assign_splits(list(reversed(_many())), 0.15)} == {s.id: s.split for s in a}


def test_assign_splits_never_evals_long_documents_keeps_eval_and_zero_disables():
    from dataclasses import replace
    from app.synth.scenarios import assign_splits
    out = assign_splits(_many(), 1.0)
    assert all(s.split == ('train' if s.category == 'idle_long_document' else 'eval') for s in out)
    marked = [replace(s, split='eval') if i == 1 else s for i, s in enumerate(_many(10))]
    assert assign_splits(marked, 0.0)[1].split == 'eval'
    assert all(s.split == 'train' for i, s in enumerate(assign_splits(marked, 0.0)) if i != 1)
