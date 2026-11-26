"""v3 grid: quotas, validation, adaptation plan, residual quotas and request files."""

import json
from collections import Counter

from app.synth.grid import (ADAPT_PLAN, GROUPS, apply_old_splits, build_adapt_prompt, build_grid_prompt,
                            expected_actions, export_grid_requests, plan_adaptation, remaining_quotas)
from app.synth.points import ToolScript
from app.synth.scenarios import Scenario, parse_scenarios, scenario_to_json


def v3(group, text='what year did abbey road come out? ok', tools=1, **kw):
    t = [{'trigger_query_contains': 'abbey', 'result_text': 'Abbey Road came out in 1969.', 'status': 'lookup_ready',
          'delay_s': 2}] * tools
    ins = text if tools else None
    row = {'id': f'{group}-x', 'category': 'v3_grid', 'factors': {'group': group}, 'text': text,
           'instruction': ins, 'instruction_position': 'start' if ins else 'none', 'tools': t, 'noise': {},
           'split': 'train', **kw}
    return json.dumps(row)


def old(cat, i):
    return Scenario(id=f'{cat}-{i}', category=cat, text=f'need the population of town {i} please',
                    instruction=f'need the population of town {i} please', instruction_position='start',
                    tools=[ToolScript('population', 'About 5,000 people.')])


def test_quotas_sum_and_templates():
    assert sum(g.quota for g in GROUPS.values()) == 480
    assert all(g.template in {f'T{i}' for i in range(1, 10)} for g in GROUPS.values())
    assert expected_actions('two_in_flight') == Counter({'delegate': 2, 'skip': 1, 'respond': 1})
    assert expected_actions('nfm_other') == Counter({'idle': 2})


def test_validation():
    good, bad = parse_scenarios(v3('respond_paused'))
    assert len(good) == 1 and not bad and good[0].factors == {'group': 'respond_paused'}
    _, bad = parse_scenarios(v3('respond_paused').replace('lookup_ready', 'lookup_failed'))
    assert bad and 'never fail' in bad[0]
    _, bad = parse_scenarios(v3('two_in_flight'))
    assert bad and 'needs 2 tools' in bad[0]
    _, bad = parse_scenarios(v3('nfm_other', tools=0, instruction='what year did abbey road come out?',
                                instruction_position='start'))
    assert bad and 'no instruction' in bad[0]
    row = json.loads(v3('respond_paused'))
    del row['factors']
    _, bad = parse_scenarios(json.dumps(row))
    assert bad and 'needs factors' in bad[0]
    _, bad = parse_scenarios(v3('made_up'))
    assert bad and 'unknown v3 group' in bad[0]


def test_adaptation_plan_follows_counts_and_never_overfills():
    olds = [old('lookup_stale_skip', i) for i in range(49)] + [old('lookup_failed', i) for i in range(10)]
    plan = plan_adaptation(olds)
    assert len(plan['skip_answered']) == 30 and len(plan['skip_moved']) == 19
    assert len(plan['skip_bad_result']) == 10  # short category gives fewer
    planned = {g: sum(n for gg, n in v if gg == g) for v in ADAPT_PLAN.values() for g, _ in v}
    assert all(planned.get(g, 0) <= GROUPS[g].quota for g in GROUPS)


def test_remaining_quotas():
    rq = remaining_quotas({'respond_paused': 100, 'skip_moved': 19})
    assert rq['respond_paused'] == 0 and rq['skip_moved'] == 41 and rq['interrupt'] == 20


def test_adapt_prompt_rules():
    olds = [old('lookup_stale_skip', i) for i in range(3)]
    p = build_adapt_prompt(olds, 'skip_answered', 0)
    assert 'at least one full sentence' in p.lower() and '"adapted_from"' in p and '-v3' in p
    assert all(o.id in p for o in olds)
    assert 'DIFFERENT question' in build_adapt_prompt(olds, 'skip_bad_result', 0)


def test_apply_old_splits():
    good, _ = parse_scenarios(v3('respond_paused', factors={'group': 'respond_paused', 'adapted_from': 'a-1'}))
    out = apply_old_splits(good, {'a-1': {'split': 'eval'}})
    assert out[0].split == 'eval'


def test_export_writes_only_residual_groups(tmp_path):
    seeds = tmp_path / 'seeds.jsonl'
    seed = json.loads(v3('interrupt', text='what year did abbey road come out? it came out in 1975 obviously'))
    seed['noise'] = {'contradiction': 'it came out in 1975 obviously'}
    seeds.write_text(json.dumps(seed) + '\n')
    adapted = tmp_path / 'adapted.jsonl'
    adapted.write_text(''.join(v3('respond_paused').replace('respond_paused-x', f'r{i}') + '\n' for i in range(90)))
    paths = export_grid_requests(tmp_path / 'req', 0, seeds, adapted)
    names = {p.name.split('.')[0] for p in paths}
    assert 'respond_paused' not in names and 'interrupt' in names
    row = json.loads((tmp_path / 'req' / 'interrupt.jsonl').read_text())
    assert row['n'] == 20 and 'Examples' in row['prompt']


def test_not_for_me_prompt_asks_for_request_like_phrasing():
    p = build_grid_prompt('nfm_quoted', 5, 0, [])
    assert 'request-like' in p and 'Write exactly 5' in p
