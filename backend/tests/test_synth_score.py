import pytest

from app.synth.score import DIMENSIONS, score

COND = {'moment': 'just_typed', 'doc_len_bucket': '<30', 'entity_kind': 'none',
        'instruction_position': 'unknown', 'session_kind': 'real'}


def mark(span, kind='filler'):
    return {'action': 'mark', 'kind': kind, 'span': span, 'style': 'highlight'}


IDLE = {'action': 'idle'}


def row(pid, gold, **cond):
    return {'point_id': pid, 'session_id': 's', 'stream_text': 'x', 'gold': gold,
            'condition': {**COND, **cond}, 'contract_fingerprint': 'f'}


def pred(pid, action):
    return {'point_id': pid, 'action': action}


ROWS = [
    row('a', mark('um'), moment='after_pause', entity_kind='filler'),
    row('b', mark('uh'), entity_kind='filler'),
    row('c', mark('you know'), doc_len_bucket='30-100'),
    row('d', IDLE),
    row('e', IDLE, moment='after_pause'),
    row('f', {'action': 'respond', 'text': 'hi'}),
    row('g', IDLE, doc_len_bucket='300+'),
]
PREDS = [
    pred('a', mark('um')),            # correct mark
    pred('b', mark('uhh')),           # wrong span: miss for recall, still a mark
    pred('c', None),                  # unparseable on a gold mark
    pred('d', mark('um')),            # false mark
    pred('e', IDLE),
    pred('f', IDLE),                  # wrong action, gold non-mark
    pred('g', IDLE),
]


def test_exact_overall_metrics():
    o = score(ROWS, PREDS)['overall']
    assert o['mark_recall'] == {'n': 3, 'value': pytest.approx(1 / 3)}
    assert o['false_mark_rate'] == {'n': 4, 'value': pytest.approx(1 / 4)}
    assert o['mark_precision'] == {'n': 3, 'value': pytest.approx(1 / 3)}  # 3 predicted marks, 1 correct
    assert o['idle_correctness'] == {'n': 3, 'value': pytest.approx(2 / 3)}


def test_per_action_accuracy():
    acc = score(ROWS, PREDS)['overall']['accuracy']
    assert acc['mark'] == {'n': 3, 'value': pytest.approx(2 / 3)}  # by name: the wrong span still matches
    assert acc['idle'] == {'n': 3, 'value': pytest.approx(2 / 3)}
    assert acc['respond'] == {'n': 1, 'value': 0.0}
    for name in ('delegate', 'integrate', 'skip'):
        assert acc[name] == {'n': 0, 'value': None}


def test_wrong_span_gold_non_mark_is_a_false_mark_only_when_gold_is_non_mark():
    rows = [row('a', mark('um')), row('b', IDLE)]
    o = score(rows, [pred('a', mark('hmm')), pred('b', mark('hmm'))])['overall']
    assert o['mark_recall']['value'] == 0.0
    assert o['false_mark_rate'] == {'n': 1, 'value': 1.0}
    assert o['mark_precision'] == {'n': 2, 'value': 0.0}


def test_no_division_by_zero():
    o = score([row('a', IDLE)], [pred('a', IDLE)])['overall']
    assert o['mark_recall'] == {'n': 0, 'value': None}
    assert o['mark_precision'] == {'n': 0, 'value': None}
    assert o['idle_correctness'] == {'n': 1, 'value': 1.0}
    assert score([], [])['overall']['mark_recall'] == {'n': 0, 'value': None}


def test_missing_prediction_counts_as_unparseable():
    o = score([row('a', mark('um'))], [])['overall']
    assert o['mark_recall'] == {'n': 1, 'value': 0.0}


def test_per_condition_counts_sum_to_totals():
    res = score(ROWS, PREDS)
    total = res['overall']
    for dim in DIMENSIONS:
        by = res['by_condition'][dim]
        for metric in ('mark_recall', 'false_mark_rate', 'mark_precision', 'idle_correctness'):
            assert sum(v[metric]['n'] for v in by.values()) == total[metric]['n']
        for name in total['accuracy']:
            assert sum(v['accuracy'][name]['n'] for v in by.values()) == total['accuracy'][name]['n']
    assert res['by_condition']['moment']['after_pause']['mark_recall'] == {'n': 1, 'value': 1.0}
    assert res['n'] == 7


# ---------- span metrics ----------

def mm(spans):
    return {'action': 'mark', 'kind': 'filler', 'spans': spans, 'style': 'highlight'}


def one(gold, predicted, **cond):
    return score([row('p', gold, **cond)], [pred('p', predicted)])['overall']


def test_partial_list_gives_half_recall_full_precision_not_exact():
    o = one(mm(['a', 'b']), mm(['a']))
    assert o['span_recall'] == {'n': 2, 'value': 0.5}
    assert o['span_precision'] == {'n': 1, 'value': 1.0}
    assert o['mark_exact'] == {'n': 1, 'value': 0.0}
    assert o['mark_recall'] == {'n': 1, 'value': 0.0}
    assert o['mark_precision'] == {'n': 1, 'value': 0.0}


def test_exact_list_is_exact_in_any_order_and_multiset():
    o = one(mm(['a', 'b']), mm(['b', 'a']))
    assert o['mark_exact']['value'] == 1.0 and o['mark_recall']['value'] == 1.0
    assert o['span_recall']['value'] == 1.0 and o['span_precision']['value'] == 1.0
    assert one(mm(['a', 'a']), mm(['a']))['mark_exact']['value'] == 0.0
    assert one(mm(['a', 'a']), mm(['a']))['span_recall']['value'] == 0.5
    assert one(mm(['a']), mm(['a', 'a']))['span_precision']['value'] == 0.5


def test_v1_single_span_and_v2_list_cross_forms_are_defined():
    assert one(mm(['a', 'b']), mark('a'))['span_recall']['value'] == 0.5
    assert one(mm(['a', 'b']), mark('a'))['mark_exact']['value'] == 0.0
    assert one(mark('a'), mm(['a', 'b']))['span_precision']['value'] == 0.5
    assert one(mark('a'), mm(['a', 'b']))['mark_exact']['value'] == 0.0
    assert one(mark('a'), mm(['a']))['mark_exact']['value'] == 1.0   # legacy gold == one-item list
    assert one(mm(['a']), mark('a'))['mark_exact']['value'] == 1.0


def test_unparseable_or_non_mark_prediction_has_no_spans_and_empty_denominators_are_none():
    o = one(mm(['a']), None)
    assert o['span_recall'] == {'n': 1, 'value': 0.0}
    assert o['span_precision'] == {'n': 0, 'value': None}
    assert one(mm(['a']), IDLE)['mark_exact']['value'] == 0.0
    assert one(mm(['a']), {'action': 'mark'})['span_recall']['value'] == 0.0   # a mark without valid spans
    o = one(IDLE, IDLE)
    assert o['span_recall'] == {'n': 0, 'value': None} and o['mark_exact'] == {'n': 0, 'value': None}


def test_per_condition_span_counts_sum_to_totals():
    rows = [row('a', mm(['a', 'b']), moment='after_pause'), row('b', mm(['c']), moment='just_typed'),
            row('c', IDLE, moment='just_typed')]
    preds = [pred('a', mm(['a'])), pred('b', mm(['c', 'x'])), pred('c', mark('z'))]
    res = score(rows, preds)
    for key in ('span_recall', 'span_precision', 'mark_exact'):
        for dim in DIMENSIONS:
            parts = res['by_condition'][dim].values()
            assert sum(m[key]['n'] for m in parts) == res['overall'][key]['n'], (key, dim)


def test_followup_and_restart_moments_are_scored_as_their_own_groups():
    rows = [row('a', IDLE, moment='followup'), row('b', mark('um'), moment='restart'), row('c', IDLE)]
    res = score(rows, [pred('a', IDLE), pred('b', mark('um')), pred('c', mark('x'))])
    moments = res['by_condition']['moment']
    assert set(moments) == {'followup', 'restart', 'just_typed'}
    assert moments['followup']['idle_correctness'] == {'n': 1, 'value': 1.0}
    assert moments['restart']['mark_exact'] == {'n': 1, 'value': 1.0}
