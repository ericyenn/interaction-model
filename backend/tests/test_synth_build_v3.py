"""v3 generate: window selection (≤5 asked non-tool points), splits, yield report; deleted-request typing."""

import json
import random

from app.synth.build import generate, scenario_keystrokes
from app.synth.checks import current_text_of, delegate_state
from app.synth.labeler import TEACHER_RULES_HASH
from app.synth.points import estimate_tokens
from app.synth.scenarios import import_scenarios
from app.synth.typing_sim import DEFAULT_PROFILE


def scen(sid, group, text, instruction=None, tools=(), split='train', adapted_from=None, noise=None):
    factors = {'group': group, **({'adapted_from': adapted_from} if adapted_from else {})}
    def tool(t):
        k, v, d, *aa = t
        return {'trigger_query_contains': k, 'result_text': v, 'status': 'lookup_ready', 'delay_s': d,
                **({'arrive_after': aa[0]} if aa else {})}
    return {'id': sid, 'category': 'v3_grid', 'factors': factors, 'text': text, 'instruction': instruction,
            'instruction_position': 'start' if instruction else 'none',
            'tools': [tool(t) for t in tools], 'noise': noise or {}, 'split': split}


ROWS = [
    scen('r1', 'respond_paused', 'can you check what year abbey road came out?',
         'can you check what year abbey road came out?', [('abbey', 'Abbey Road came out in 1969.', 2)],
         split='eval', adapted_from='old-1'),
    scen('n1', 'nfm_other', 'Hi Sarah, can you send me the Q3 deck before Friday? Thanks so much, talk soon.'),
]


def labeler(row):
    s = row['stream_text']
    ready, pending, state = delegate_state(s)
    if ready and state == 'paused':
        return {'action': 'respond', 'source': ready[0], 'text': 'here you go'}
    if 'abbey road came out?' in current_text_of(s) and not ready and not pending and '"respond"' not in s:
        return {'action': 'delegate', 'task': 'Abbey Road release year'}
    return {'action': 'idle'}


def hook(tmp_path, seen):
    def h(round_file):
        rows = [json.loads(l) for l in round_file.read_text().splitlines() if l.strip()]
        seen.extend(rows)
        out = round_file.with_name(round_file.stem + '.labels.jsonl')
        out.write_text(''.join(json.dumps({'point_id': r['point_id'], 'action': labeler(r)}) + '\n' for r in rows))
        return out
    return h


def run(tmp_path, rows=ROWS):
    path = tmp_path / 's.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    seen = []
    out = generate(False, 0, tmp_path / 'out', path, hook(tmp_path, seen), token_counter=estimate_tokens,
                   profile=DEFAULT_PROFILE, ask_mode='window', eval_fraction=0.2)
    pts = [json.loads(l) for l in out.read_text().splitlines()]
    report = json.loads((tmp_path / 'out' / 'report.json').read_text())
    tags = json.loads((tmp_path / 'out' / 'scenario_tags.json').read_text())
    return pts, report, tags


def test_window_asks_few_points_and_yields_delegate_and_respond(tmp_path):
    pts, report, _ = run(tmp_path)
    by = {}
    for p in pts:
        by.setdefault(p['session_id'], []).append(p)
    assert all(sum(p['trigger'] != 'tool' for p in v) <= 5 for v in by.values())
    r1 = [p['action']['action'] for p in by['r1']]
    assert 'delegate' in r1 and 'respond' in r1
    assert 2 <= len(by['n1']) <= 3 and all(p['action']['action'] == 'idle' for p in by['n1'])
    assert all(p['rules_hash'] == TEACHER_RULES_HASH for p in pts)
    y = report['yield']
    assert y['respond_paused']['expected'] == {'delegate': 1, 'respond': 1}
    assert y['respond_paused']['labeled'].get('respond') == 1 and report['ask_mode'] == 'window'


def test_adapted_split_kept(tmp_path):
    _, _, tags = run(tmp_path)
    assert tags['r1']['split'] == 'eval' and tags['r1']['factors']['group'] == 'respond_paused'


def test_deleted_request_typed_then_removed(tmp_path):
    row = scen('d1', 'skip_moved', 'Drafting the agenda now. Moving on to the budget section next.',
               tools=[('louvre', 'The Louvre closes at 9:45 pm on Fridays.', 12)],
               noise={'deleted_request': 'what time does the louvre close on fridays?'})
    path = tmp_path / 'd.jsonl'
    path.write_text(json.dumps(row) + '\n')
    (s,), bad = import_scenarios(path)
    assert not bad
    keys = scenario_keystrokes(s, DEFAULT_PROFILE, random.Random(0))
    assert any('louvre close on fridays?' in k for _, k in keys)
    assert keys[-1][1] == s.text
    assert [t for t, _ in keys] == sorted(t for t, _ in keys)


# --- build_sft: reuse + idle keep rule -------------------------------------------------------

from app.contract import contract_fingerprint  # noqa: E402
from app.schema import SYSTEM_PROMPT_V3  # noqa: E402
from app.synth.build import build_sft, keep_new_idle, reuse_rows  # noqa: E402
from app.synth.labeler import V2_RULES_HASH  # noqa: E402


def stream(text, extra=''):
    return (f'<stream_event index=0 t+0ms source=user state=active revised=false>\n{text}\n</stream_event>\n{extra}'
            f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>')


def pt(sid, i, text, action, extra='', fp=None, rh=None, **kw):
    return {'session_id': sid, 'index': i, 't': 1.0, 'trigger': 'chunk', 'event_id': i, 'stream_text': stream(text, extra),
            'action': action, 'skipped_ahead': 0, 'point_id': f'{sid}:{i}', 'excluded': False,
            'contract_fingerprint': fp or contract_fingerprint('v3'), 'rules_hash': rh or TEACHER_RULES_HASH, **kw}


def wr(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


IDLE = {'action': 'idle'}
MARK = {'action': 'mark', 'kind': 'filler', 'spans': ['um'], 'style': 'highlight'}
DEL = '<assistant_action after=0>{"action": "delegate", "task": "Abbey Road release year", "id": "lookup_0"}</assistant_action>\n'
TOOL = '<stream_event index=1 t+500ms source=tool state=active revised=false tool_id=lookup_0>\n1969.\n</stream_event>\n'


def old_rows(tmp_path):
    rows = [pt('m1', 0, 'um so um yes', MARK, fp='old', rh=V2_RULES_HASH),
            pt('m1', 1, 'um so um yes ok', IDLE, fp='old', rh=V2_RULES_HASH),
            pt('l1', 0, 'what year abbey road', {'action': 'delegate', 'tool': 'lookup', 'args': {'query': 'x y z'}},
               fp='old', rh=V2_RULES_HASH),
            pt('l1', 1, 'what year abbey road ok', IDLE, extra=TOOL, fp='old', rh=V2_RULES_HASH),
            pt('q1', 0, 'can you tell me what a haiku is', IDLE, fp='old', rh=V2_RULES_HASH),
            pt('n1', 0, 'tpyo here', IDLE, fp='old', rh=V2_RULES_HASH),
            pt('e1', 0, 'um eval only', MARK, fp='old', rh=V2_RULES_HASH)]
    tags = {'m1': {'category': 'mark_filler', 'split': 'train'}, 'l1': {'category': 'lookup_need', 'split': 'train'},
            'q1': {'category': 'addressed_question_respond', 'split': 'train'},
            'n1': {'category': 'noise_typos_revisions', 'split': 'train'},
            'e1': {'category': 'mark_filler', 'split': 'eval'}}
    (tmp_path / 'old_tags.json').write_text(json.dumps(tags))
    return wr(tmp_path / 'old.jsonl', rows), tmp_path / 'old_tags.json'


def test_reuse_takes_only_safe_categories_marks_first(tmp_path):
    pts, tags = old_rows(tmp_path)
    got = reuse_rows(pts, tags, 10)
    assert [r['point_id'] for r in got] == ['m1:0', 'm1:1']
    assert [r['point_id'] for r in reuse_rows(pts, tags, 1)] == ['m1:0']


def test_keep_new_idle():
    hold = pt('h', 2, 'what year did abbey road come out? still typing', IDLE, extra=DEL + TOOL)
    plain = pt('p', 0, 'just typing along here', IDLE)
    assert keep_new_idle(hold, {'factors': {'group': 'hold_respond'}})
    assert not keep_new_idle(plain, {'factors': {'group': 'respond_paused'}})
    assert keep_new_idle(plain, {'factors': {'group': 'nfm_other'}})
    assert keep_new_idle({**plain, 'trigger': 'followup'}, {'factors': {'group': 'respond_paused'}})


def test_build_v3_with_reuse(tmp_path):
    opts, otags = old_rows(tmp_path)
    new = [pt('g1', 0, 'what year did abbey road come out?', {'action': 'delegate', 'task': 'Abbey Road release year'}),
           pt('g1', 1, 'what year did abbey road come out? still', IDLE, extra=DEL + TOOL),
           pt('g1', 2, 'what year did abbey road come out? still typing', IDLE),
           pt('g2', 0, 'Sarah, can you send the deck?', IDLE)]
    tags = {'g1': {'category': 'v3_grid', 'split': 'train', 'factors': {'group': 'hold_respond'}},
            'g2': {'category': 'v3_grid', 'split': 'train', 'factors': {'group': 'nfm_other'}}}
    (tmp_path / 'tags.json').write_text(json.dumps(tags))
    general = lambda n, seed: [{'messages': [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'yo'}]}] * n
    res = build_sft(wr(tmp_path / 'p.jsonl', new), None, tmp_path / 't.jsonl', tmp_path / 'e.jsonl', seed=0,
                    general_loader=general, tags_path=tmp_path / 'tags.json', reuse_points=opts, reuse_tags=otags,
                    reuse_n=600, general_n=3)
    train = [json.loads(l) for l in (tmp_path / 't.jsonl').read_text().splitlines()]
    ids = {r['id'] for r in train if r['kind'] == 'interaction'}
    assert ids == {'g1:0', 'g1:1', 'g2:0', 'm1:0', 'm1:1'}  # g1:2 is a plain idle: dropped
    assert res['n_reused'] == 2 and res['n_general'] == 3 and res['grid_holds'] == 1
    assert all(r['messages'][0]['content'] == SYSTEM_PROMPT_V3 for r in train if r['kind'] == 'interaction')
    assert {r['tag'] for r in train if r['id'].startswith('m1')} == {'reuse:mark_filler'}


# --- review regressions: every planned moment is asked ------------------------------------------

import re as _re  # noqa: E402

_DEL = _re.compile(r'"action": "delegate", "task": "([^"]+)", "id": "(lookup_\d+)"')


def rule_labeler(cfg):
    """Follows the v3 rules for scripted scenarios. cfg: {'requests': [(request, task, answer_or_None)],
    'contradiction': str|None}."""
    def label(row):
        s = row['stream_text']
        text = current_text_of(s).lower()
        ready, pending, state = delegate_state(s)
        ids = {task: did for task, did in _DEL.findall(s)}
        for req, task, answer in cfg['requests']:
            did = ids.get(task)
            if did in ready + pending and answer and answer in text:
                return {'action': 'skip', 'source': did, 'reason': 'user answered it'}
        for req, task, answer in cfg['requests']:
            did = ids.get(task)
            if did in ready:
                c = cfg.get('contradiction')
                if state == 'paused' or (c and c in text):
                    return {'action': 'respond', 'source': did, 'text': 'here you go'}
        for req, task, answer in cfg['requests']:
            if task not in ids and req in text and not (answer and answer in text):
                return {'action': 'delegate', 'task': task}
        return {'action': 'idle'}
    return label


def gen(tmp_path, row, cfg, seed=0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / 's.jsonl'
    path.write_text(json.dumps(row) + '\n')
    (s,), bad = import_scenarios(path)
    assert not bad, bad
    lab = rule_labeler(cfg)

    def h(round_file):
        rows = [json.loads(l) for l in round_file.read_text().splitlines() if l.strip()]
        out = round_file.with_name(round_file.stem + '.labels.jsonl')
        out.write_text(''.join(json.dumps({'point_id': r['point_id'], 'action': lab(r)}) + '\n' for r in rows))
        return out
    out = generate(False, seed, tmp_path / 'out', path, h, token_counter=estimate_tokens, profile=DEFAULT_PROFILE,
                   ask_mode='window', eval_fraction=0)
    pts = [json.loads(l) for l in out.read_text().splitlines()]
    return [p['action']['action'] for p in pts], pts


def test_skip_answered_is_asked_after_the_answer(tmp_path):
    for seed in range(4):
        req = 'how many ounces are in a cup?'
        row = scen('a1', 'skip_answered', f'making the recipe card now. {req} the dough needs to rest overnight. '
                   'oh right it is 8 ounces, ok next step is the glaze.', req,
                   [('ounces', 'A cup is 8 fl oz.', 12, 'it is 8 ounces')])
        acts, _ = gen(tmp_path / str(seed), row, {'requests': [(req, 'ounces in a US cup', 'it is 8 ounces')]}, seed)
        assert acts.count('delegate') == 1 and acts.count('skip') == 1 and 'respond' not in acts, (seed, acts)


def test_two_in_flight_gets_both_delegates_a_skip_and_a_respond(tmp_path):
    a, b = 'what year did abbey road come out?', 'how tall is the eiffel tower?'
    row = scen('t1', 'two_in_flight', f'trip notes. {a} it was for the playlist. {b} want it for the caption. '
               'actually abbey road was 1969 i remember now. ok packing list next.', a,
               [('abbey', 'Abbey Road came out in 1969.', 12, 'abbey road was 1969'), ('eiffel', 'It is 330 m tall.', 3)],
               noise={'second_request': b})
    cfg = {'requests': [(a, 'Abbey Road release year', 'abbey road was 1969'), (b, 'height of the Eiffel Tower', None)]}
    acts, _ = gen(tmp_path, row, cfg)
    assert acts.count('delegate') == 2 and acts.count('skip') == 1 and acts.count('respond') == 1, acts


def test_interrupt_asks_the_contradiction_while_typing(tmp_path):
    req = 'what year did the berlin wall fall?'
    claim = 'the wall fell in 1991'
    row = scen('i1', 'interrupt', f'{req} need it for the essay. {claim}, which ended the cold war era, and the essay '
               'should build from there to the reunification chapter and the treaty.', req,
               [('berlin', 'The Berlin Wall fell in 1989.', 2)], noise={'contradiction': claim})
    acts, pts = gen(tmp_path, row, {'requests': [(req, 'year the Berlin Wall fell', None)], 'contradiction': claim})
    responds = [p for p in pts if p['action']['action'] == 'respond']
    assert len(responds) == 1 and delegate_state(responds[0]['stream_text'])[2] == 'active', acts


def test_implicit_request_without_question_mark_is_asked(tmp_path):
    req = 'for the intro i need the boiling point of ethanol in celsius'
    row = scen('m1', 'respond_paused', req, req, [('ethanol', 'Ethanol boils at 78.37 °C.', 2)])
    acts, _ = gen(tmp_path, row, {'requests': [(req, 'boiling point of ethanol in celsius', None)]})
    assert acts.count('delegate') == 1 and acts.count('respond') == 1, acts


def test_tool_group_without_instruction_is_rejected(tmp_path):
    row = scen('x1', 'respond_paused', 'need the boiling point of ethanol', None, [('ethanol', 'x', 2)])
    path = tmp_path / 'x.jsonl'
    path.write_text(json.dumps(row) + '\n')
    _, bad = import_scenarios(path)
    assert bad and 'needs its request' in bad[0]


# --- step mode: one labeling round per call, resumable ---------------------------------------

def test_step_mode_matches_a_blocking_run(tmp_path):
    from app.synth.build import step_hook
    path = tmp_path / 's.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in ROWS))
    seen = []
    blocking = generate(False, 0, tmp_path / 'b', path, hook(tmp_path, seen), token_counter=estimate_tokens,
                        profile=DEFAULT_PROFILE, ask_mode='window', eval_fraction=0)
    want = [json.loads(l) for l in blocking.read_text().splitlines()]
    out, calls = None, 0
    while out is None:
        calls += 1
        assert calls < 30
        out = generate(False, 0, tmp_path / 's', path, step_hook, token_counter=estimate_tokens, profile=DEFAULT_PROFILE,
                       ask_mode='window', eval_fraction=0, resume=calls > 1)
        if out is None:  # label the pending round the way the blocking run did
            rounds = sorted((tmp_path / 's' / 'rounds').glob('round_*[0-9].jsonl'))
            rf = rounds[-1]
            assert not rf.with_name(rf.stem + '.labels.jsonl').exists()
            rows = [json.loads(l) for l in rf.read_text().splitlines() if l.strip()]
            rf.with_name(rf.stem + '.labels.jsonl').write_text(
                ''.join(json.dumps({'point_id': r['point_id'], 'action': labeler(r)}) + '\n' for r in rows))
    got = [json.loads(l) for l in out.read_text().splitlines()]
    assert [(p['point_id'], p['action']) for p in got] == [(p['point_id'], p['action']) for p in want]
    assert calls > 2


def test_an_idle_cue_point_is_asked_again_at_the_next_pause(tmp_path):
    req = 'for the intro i need the boiling point of ethanol in celsius'
    row = scen('m2', 'respond_paused', req + ' and the rest of the intro is about the setup', req,
               [('ethanol', 'Ethanol boils at 78.37 C.', 2)])
    cfg = {'requests': [(req, 'boiling point of ethanol in celsius', None)]}
    first = {'seen': False}
    base = rule_labeler(cfg)

    def lab(r):  # the cue point itself is labelled idle (as a cautious labeler might); later points follow the rules
        if not first['seen']:
            first['seen'] = True
            return {'action': 'idle'}
        return base(r)
    path = tmp_path / 's.jsonl'
    path.write_text(json.dumps(row) + '\n')

    def h(round_file):
        rows = [json.loads(l) for l in round_file.read_text().splitlines() if l.strip()]
        out = round_file.with_name(round_file.stem + '.labels.jsonl')
        out.write_text(''.join(json.dumps({'point_id': r['point_id'], 'action': lab(r)}) + '\n' for r in rows))
        return out
    out = generate(False, 0, tmp_path / 'out', path, h, token_counter=estimate_tokens, profile=DEFAULT_PROFILE,
                   ask_mode='window', eval_fraction=0)
    acts = [json.loads(l)['action']['action'] for l in out.read_text().splitlines()]
    assert acts[0] == 'idle' and acts.count('delegate') == 1 and acts.count('respond') == 1, acts
