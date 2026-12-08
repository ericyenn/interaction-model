"""DPO round labeling rules (plan 2026-12-02): speak by relevance, reactions may land mid-sentence."""
from app.synth.checks import at_boundary, check_point
from app.synth.labeler import TEACHER_RULES_DPO, TEACHER_RULES_V4


def stream(text, state='active'):
    return (f'<stream_event index=0 t+0ms source=user state={state} revised=false>\n{text}\n</stream_event>\n'
            f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>')


BC = {'action': 'backchannel', 'emotion': 'fear', 'level': 2, 'text': 'oh no'}


def test_dpo_rules_change_only_timing():
    assert 'Do not wait for a pause' in TEACHER_RULES_DPO and 'user moved on' in TEACHER_RULES_DPO
    assert 'mid-sentence right after the words that carry it' in TEACHER_RULES_DPO
    assert 'the latest user event is state=paused (tool events do not count)' not in TEACHER_RULES_DPO
    assert TEACHER_RULES_V4 != TEACHER_RULES_DPO


def test_comma_counts_as_a_boundary_only_when_asked():
    s = stream('and then the brakes failed,')
    assert not at_boundary(s) and at_boundary(s, commas=True)


def test_dpo_checks_allow_a_mid_sentence_reaction():
    s = stream('and then the brakes failed')
    assert any('boundary' in p for p in check_point(s, BC, version='v4'))
    assert check_point(s, BC, version='v4', rules='dpo') == []


def test_dpo_scenarios_may_mix_reaction_text_and_tools():
    from app.synth.scenarios import parse_scenarios
    import json
    row = {'id': 'mix-1', 'category': 'dpo', 'text': 'my dog died last week. also what year did abbey road come out?',
           'instruction': None, 'instruction_position': 'none', 'split': 'train',
           'tools': [{'trigger_query_contains': 'abbey', 'result_text': 'Abbey Road came out in 1969.', 'status': 'lookup_ready', 'delay_s': 4}]}
    good, bad = parse_scenarios(json.dumps(row))
    assert bad == [] and good[0].category == 'dpo' and good[0].tools
