"""v4 reaction metrics (plan 2026-11-26 Task 10)."""
from app.synth.score import score


def _s(text, state):
    s = f'<stream_event index=0 t+0ms source=user state=active revised=false>\n{text}\n</stream_event>\n'
    if state == 'paused':
        s += '<stream_event index=1 t+2000ms source=user state=paused revised=false>\n\n</stream_event>\n'
    return s + f'<current_text>\n{text}\n</current_text>\n<PREDICT_THIS_ACTION>'


IDLE = {'action': 'idle'}


def bc(e='joy', lvl=2, text='ha nice'):
    return {'action': 'backchannel', 'emotion': e, 'level': lvl, 'text': text}


def _run(cases):
    rows = [{'point_id': str(i), 'gold': g, 'stream_text': _s(t, st), 'condition': {}} for i, (g, _, t, st) in enumerate(cases)]
    preds = [{'point_id': str(i), 'action': p} for i, (_, p, _, _) in enumerate(cases)]
    return score(rows, preds)['overall']


def test_false_reaction_rate_and_recall():
    o = _run([(IDLE, bc(), 'fine.', 'paused'), (IDLE, IDLE, 'fine.', 'paused'),
              (bc(), bc(), 'lol.', 'paused'), (bc(), IDLE, 'lol.', 'paused')])
    assert o['false_reaction_rate'] == {'n': 2, 'value': 0.5}
    assert o['reaction_recall'] == {'n': 2, 'value': 0.5}
    assert o['accuracy']['backchannel'] == {'n': 2, 'value': 0.5}


def test_premature_reaction_on_holds():
    # gold-idle holds: typing at a boundary, or paused mid-clause; a reaction there is premature
    o = _run([(IDLE, bc(), 'why did the chicken cross the road?', 'active'), (IDLE, IDLE, 'and then she', 'paused'),
              (IDLE, bc(), 'it was fine.', 'paused')])
    assert o['premature_reaction'] == {'n': 2, 'value': 0.5}


def test_emotion_level_and_text_cap():
    o = _run([(bc('joy', 2), bc('joy', 3, 'ha'), 'x.', 'paused'), (bc('anger', 2), bc('sadness', 2), 'x.', 'paused'),
              (bc('fear', 3), bc('fear', 3, ' '.join(['w'] * 11)), 'x.', 'paused'), (bc(), IDLE, 'x.', 'paused')])
    assert o['emotion_agreement'] == {'n': 3, 'value': 2 / 3}
    assert o['level_agreement'] == {'n': 2, 'value': 0.5}  # over emotion-matched reactions
    assert o['text_within_cap'] == {'n': 3, 'value': 2 / 3}


def test_emotion_acceptable_uses_row_set_or_gold():
    # v4.1: a row may carry `acceptable` (gold plus defensible alternatives); without it, only gold counts
    rows = [{'point_id': '0', 'gold': bc('fear'), 'acceptable': ['fear', 'surprise'], 'stream_text': _s('x.', 'paused'), 'condition': {}},
            {'point_id': '1', 'gold': bc('anger'), 'stream_text': _s('x.', 'paused'), 'condition': {}},
            {'point_id': '2', 'gold': bc('joy'), 'acceptable': ['joy'], 'stream_text': _s('x.', 'paused'), 'condition': {}},
            {'point_id': '3', 'gold': bc('joy'), 'stream_text': _s('x.', 'paused'), 'condition': {}}]
    preds = [{'point_id': '0', 'action': bc('surprise')}, {'point_id': '1', 'action': bc('sadness')},
             {'point_id': '2', 'action': bc('joy')}, {'point_id': '3', 'action': IDLE}]
    o = score(rows, preds)['overall']
    assert o['emotion_acceptable'] == {'n': 3, 'value': 2 / 3}
    assert o['emotion_agreement'] == {'n': 3, 'value': 1 / 3}
