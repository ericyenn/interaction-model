"""v4 labeling: boundary window, teacher rules, checks (plan 2026-11-26 Task 6)."""
from app.stream import StreamBuilder
from app.synth.batch_labeler import BoundaryCtx, select_boundary, write_rules
from app.synth.checks import at_boundary, check_point
from app.synth.labeler import TEACHER_RULES_V4, rules_for
from app.synth.points import PendingPoint

BC = {'action': 'backchannel', 'emotion': 'surprise', 'level': 3, 'text': 'wait he WHAT'}


def stream(*chunks, paused=False, prior=()):
    """Type `chunks` (cumulative text), recording `prior` actions after the chunk index given with each."""
    sb = StreamBuilder(now=lambda: 0.0)
    text, t = '', 0.0
    for i, c in enumerate(chunks):
        text += c
        t += 1.0
        sb.observe(text, typing=True, at=t)
        for after, a in prior:
            if after == i:
                sb.record_action(dict(a))
    if paused:
        sb.observe(text, typing=False, at=t + 2.0, pause_at=t + 2.0)
    return sb.render(10**6, version='v4')[0]


def point(stream_text):
    return PendingPoint(session_id='s', index=0, t=0.0, trigger='chunk', event_id=0, stream_text=stream_text)


def test_boundary_detection():
    assert at_boundary(stream('she told me she has a huge crush ', 'on my sister. '))
    assert not at_boundary(stream('she told me she has a huge crush ', 'on my '))
    assert at_boundary(stream('she told me she has a huge crush ', 'on my ', paused=True))
    assert at_boundary(stream('Why are the Irish so rich?\n'))


def test_boundary_selection_and_cap():
    ctx = BoundaryCtx(max_asks=2)
    assert not select_boundary(point(stream('she told me she has ')), ctx)
    assert select_boundary(point(stream('she told me she has a crush. ')), ctx)
    assert select_boundary(point(stream('she told me she has a crush. ', 'wow ', paused=True)), ctx)
    assert not select_boundary(point(stream('another one. ')), ctx)  # cap reached


def test_mid_clause_backchannel_rejected():
    assert check_point(stream('she told me she has a huge crush ', 'on my sister. '), BC, version='v4') == []
    probs = check_point(stream('she told me she has a huge crush ', 'on my '), BC, version='v4')
    assert any('boundary' in p for p in probs)


def test_backchannel_fields_checked():
    s = stream('he ate the whole cake. ')
    assert check_point(s, {**BC, 'level': 5}, version='v4')
    assert check_point(s, {**BC, 'text': ' '.join(['w'] * 11)}, version='v4')
    assert check_point(s, BC, version='v3')  # unknown in v3


def test_no_spacing_rule():
    """A reaction may follow the last one closely: a different emotion, or the same one at a higher level."""
    prior = [(0, {'action': 'backchannel', 'emotion': 'joy', 'level': 2, 'text': 'ha'})]
    near = stream('he ate the whole cake. ', 'and then the dog. ', prior=prior)
    assert check_point(near, BC, version='v4') == []
    assert check_point(near, {**BC, 'emotion': 'joy', 'level': 3, 'text': 'LMAO'}, version='v4') == []
    assert any('repeat' in p for p in check_point(near, {**BC, 'emotion': 'joy', 'level': 2}, version='v4'))


def test_repeat_emotion_needs_higher_level():
    prior = [(0, {'action': 'backchannel', 'emotion': 'surprise', 'level': 3, 'text': 'whoa'})]
    s = stream('he ate the whole cake. ', 'and then the dog ate the plate, the fork and the entire tablecloth too. ', prior=prior)
    assert any('repeat' in p for p in check_point(s, BC, version='v4'))
    assert check_point(s, {**BC, 'emotion': 'joy', 'level': 2, 'text': 'lmao'}, version='v4') == []


def test_rules_v4_contains_cases(tmp_path):
    for phrase in ('ha okay that\'s good', "ugh, that's awful lol", 'wait WHAT', "oh no, I'm so sorry", 'uh oh',
                   'setup', 'character'):
        assert phrase in TEACHER_RULES_V4
    assert rules_for('v4') == TEACHER_RULES_V4
    write_rules(tmp_path / 'rules.md', 'v4')
    text = (tmp_path / 'rules.md').read_text()
    assert '"action": "backchannel"' in text and TEACHER_RULES_V4 in text
