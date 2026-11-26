import random

import pytest
from fastapi.testclient import TestClient

from app import main
from app.contract import Snapshot, sample_snapshots
from app.contracts import Action, Decision
from app.controller import Controller
from app.main import create_app
from app.synth.points import LabeledPoint, SessionRun, ToolScript, run_session

IDLE = {'action': 'idle'}
MARK = {'action': 'mark', 'kind': 'date', 'style': 'highlight', 'span': 'beta'}
DELEGATE = {'action': 'delegate', 'task': 'capital of Egypt'}


def idle(_text):
    return IDLE


def burst(text, start, step=0.2):
    """Keystrokes typing `text` one character at a time from `start`."""
    return [(start + step * (i + 1), text[:i + 1]) for i in range(len(text))]


def two_bursts():
    return (burst('one two three four ', 0.0)
            + [(20.0 + 0.2 * (i + 1), 'one two three four ' + 'five six '[:i + 1]) for i in range(9)]
            + [(40.0, 'one two three four five six seven ')])


def run(keys, labeler=idle, seed=0, **kw):
    return run_session('s', keys, labeler, random.Random(seed), **kw)


def test_empty_keystrokes_give_nothing():
    assert run([]) == ([], [])


def test_every_pause_gets_a_point():
    keys = two_bursts()
    points, dropped = run(keys, latency_s=(1.2, 1.2))
    pauses = [s for s in sample_snapshots(keys) if not s.typing]
    assert len(pauses) == 3
    assert dropped == []
    assert [p.trigger for p in points].count('pause') == 3
    assert points[-1].trigger == 'pause'
    assert 'paused' in points[-1].stream_text


def test_fast_latency_gets_every_chunk_slow_latency_skips_ahead():
    keys = burst('one two three four five six seven eight nine ten eleven ', 0.0, step=0.1)
    fast, _ = run(keys, latency_s=(0.1, 0.1))
    slow, _ = run(keys, latency_s=(5.0, 5.0))
    assert fast and all(p.skipped_ahead == 0 for p in fast)
    assert any(p.skipped_ahead >= 1 for p in slow)
    assert len(slow) < len(fast)


def test_delegate_schedules_a_tool_result_after_delay_and_it_triggers_a_decision():
    keys = burst('what is the capital of Egypt? ', 0.0, step=0.05)
    tools = [ToolScript('capital of egypt', 'capital of Egypt: Cairo', delay_s=2.5)]
    seen = []

    def labeler(text):
        seen.append(text)
        return DELEGATE if len(seen) == 1 else IDLE

    points, _ = run(keys, labeler, tools=tools, latency_s=(1.2, 1.2))
    tool_points = [p for p in points if p.trigger == 'tool']
    assert len(tool_points) == 1
    tp = tool_points[0]
    assert 'tool_id=lookup_0>' in tp.stream_text and 'status=' not in tp.stream_text
    assert 'lookup_0' not in points[0].stream_text
    # the delegate finished at start + 1.2 and the result lands 2.5 s later; the decision it
    # triggers starts then, or when the slot frees up if another decision is still running
    assert tp.t >= points[0].t + 1.2 + 2.5 - 0.0011


def test_delegate_without_matching_script_falls_back_only_to_the_single_unused_script():
    keys = burst('hello there friend ', 0.0, step=0.05)
    once = {'done': False}

    def one_delegate(_t):
        if once['done']:
            return IDLE
        once['done'] = True
        return DELEGATE
    points, _ = run(keys, one_delegate, tools=[ToolScript('nomatch', 'x')])
    assert any(p.trigger == 'tool' for p in points)  # a paraphrased task still gets the only script
    once['done'] = False
    points, _ = run(keys, one_delegate, tools=[ToolScript('nomatch', 'x'), ToolScript('other', 'y')])
    assert all(p.trigger != 'tool' for p in points)  # two candidates: no guessing


def snaps(*items):
    return [Snapshot(a, t, ty) for a, t, ty in items]


def test_prompt_is_rendered_at_start_and_action_recorded_at_finish():
    # Decision A starts at 0.0 and finishes at 3.0; B starts at 3.0 (it sees the 1.0 sample and
    # A's action); the 4.0 sample arrives during B and is first seen by C, which starts at 6.0.
    s = snaps((0.0, 'alpha beta ', True), (1.0, 'alpha beta gamma ', True), (4.0, 'alpha beta gamma delta ', True))
    answers = iter([MARK, IDLE, IDLE])

    run_obj = SessionRun('s', [], random.Random(0), latency_s=(3.0, 3.0), snapshots=s)
    while run_obj.next_point() is not None:
        run_obj.answer(next(answers))
    A, B, C = run_obj.points
    assert (A.t, B.t, C.t) == (0.0, 3.0, 6.0)
    assert '<assistant_action' not in A.stream_text
    assert '<assistant_action after=1>' in B.stream_text  # recorded at 3.0, after the gamma event
    assert 'gamma' in B.stream_text and 'delta' not in B.stream_text
    assert 'delta' in C.stream_text and '<assistant_action' in C.stream_text


def test_mark_appears_as_prior_action_in_the_next_point():
    keys = burst('one two three four five six ', 0.0, step=0.3)
    answers = []

    def labeler(text):
        answers.append(text)
        return MARK if len(answers) == 1 else IDLE

    points, _ = run(keys, labeler, latency_s=(0.1, 0.1))
    assert '<assistant_action' not in points[0].stream_text
    assert '<assistant_action' in points[1].stream_text
    assert 'mark' in points[1].stream_text.split('<assistant_action', 1)[1]


def test_a_huge_first_paste_is_dropped_as_too_long():
    points, dropped = run([(0.0, 'word ' * 8000)])
    assert points == []
    assert dropped and set(dropped) == {'too-long'}


def test_a_custom_token_counter_drops_events_oldest_first_then_gives_up():
    keys = burst('one two three four five six seven eight nine ten ', 0.0, step=0.1)
    big, _ = run(keys, latency_s=(0.1, 0.1))
    small, dropped_small = run(keys, latency_s=(0.1, 0.1), token_counter=lambda t: len(t) // 2)
    assert big and small
    assert dropped_small == []
    nothing, dropped = run(keys, token_counter=lambda t: 10_000)
    assert nothing == [] and dropped and set(dropped) == {'too-long'}


def test_clearing_and_retyping_gives_a_restart_point_with_a_valid_stream():
    keys = burst('keep this old text ', 0.0, step=0.1)
    keys += [(3.0, '')]
    keys += [(3.1 + 0.1 * i, 'fresh start words '[:i + 1]) for i in range(18)]
    points, dropped = run(keys, latency_s=(0.3, 0.3))
    restarts = [p for p in points if p.trigger == 'restart']
    assert restarts and dropped == []
    for p in restarts:
        assert p.stream_text.rstrip().endswith('<PREDICT_THIS_ACTION>')
        assert '<current_text>' in p.stream_text and 'old text' not in p.stream_text


def test_a_cleared_box_makes_no_point():
    points, dropped = run([(0.0, 'hello '), (0.5, '')])
    assert all(p.stream_text for p in points)
    assert dropped == []


def test_deterministic_with_a_seeded_rng():
    keys = two_bursts()
    assert run(keys, seed=3) == run(keys, seed=3)
    assert run(keys, seed=3) != run(keys, seed=4)


def test_stepping_matches_run_session_byte_for_byte():
    keys = two_bursts()
    tools = [ToolScript('egypt', 'Cairo')]
    calls = []

    def labeler(text):
        calls.append(text)
        return DELEGATE if len(calls) == 2 else (MARK if len(calls) == 3 else IDLE)

    expected, exp_dropped = run(keys, labeler, tools=tools)
    answers = iter([DELEGATE if i == 1 else (MARK if i == 2 else IDLE) for i in range(len(expected))])
    sr = SessionRun('s', keys, random.Random(0), tools=tools)
    while sr.next_point() is not None:
        sr.answer(next(answers))
    assert sr.points == expected and sr.dropped == exp_dropped
    assert all(isinstance(p, LabeledPoint) for p in sr.points)


def test_answer_and_next_point_misuse_raises():
    sr = SessionRun('s', burst('one two three ', 0.0), random.Random(0))
    with pytest.raises(RuntimeError):
        sr.answer(IDLE)  # nothing pending
    p = sr.next_point()
    assert p is not None
    with pytest.raises(RuntimeError):
        sr.next_point()  # unanswered
    sr.answer(IDLE)
    with pytest.raises(RuntimeError):
        sr.answer(IDLE)  # already answered


# --- the replay gate: the app's recorded prompts, rebuilt through the simulator -------------

class TickingClock:
    def __init__(self): self.now = 100.0004

    def __call__(self):
        t = self.now
        self.now += .00037
        return t


class SeenPolicy:
    def __init__(self): self.seen = []

    async def decide(self, s, stream_text):
        self.seen.append(stream_text)
        return Decision(snapshot=s, selected_action='idle', action=Action(kind='idle'), provenance='tinker')


def test_simulator_reproduces_the_apps_recorded_prompts_byte_for_byte(tmp_path, monkeypatch):
    """Drive the real app in Step mode with one step per stream-moving sample, then feed the
    recorded trace snapshots to SessionRun with a latency of 10 ms. A decision then ends before the
    next sample (samples are at least 350 ms apart), so the simulator decides on exactly the
    samples the app stepped on, and the rendered prompts must be identical."""
    policy, clock, made = SeenPolicy(), TickingClock(), []

    def factory(store, source, state=None, **kw):
        made.append(Controller(store, source=source, state=state, policy=policy, clock=clock, **kw))
        return made[-1]

    monkeypatch.setattr(main, 'Controller', factory)
    words = 'Underline the dates please. We ship June 12 and then March 3rd for sure and more'.split()
    samples = []
    for i in range(2, len(words) + 1, 2):
        t = ' '.join(words[:i]) + ' '
        samples += [(t, True, .35), (t, True, .65), (t.strip(), False, 1.8)]
    with TestClient(create_app(tmp_path / 'state.sqlite')) as client:
        sid = client.post('/api/sessions', json={'source': 'tinker'}).json()['id']
        events_before = 0
        for rev, (text, typing, dt) in enumerate(samples, 1):
            clock.now += dt
            assert client.post(f'/api/sessions/{sid}/events',
                               json={'text': text, 'revision': rev, 'typing': typing}).status_code == 200
            n = len(made[-1].stream.to_json()['events'])
            if n > events_before:
                clock.now += .01
                assert client.post(f'/api/sessions/{sid}/step').status_code == 200
            events_before = n
        trace = client.get(f'/api/sessions/{sid}/trace').json()
    app_points = [p['stream_text'] for p in trace['points'] if p['stream_text']]
    assert len(app_points) >= 5 and app_points == policy.seen
    recorded = [Snapshot(s['t_ms'] / 1000, s['text'], s['typing']) for s in trace['snapshots']]
    sr = SessionRun('s', [], random.Random(0), latency_s=(0.01, 0.01), snapshots=recorded, version='v1')
    while sr.next_point() is not None:
        sr.answer(IDLE)
    assert [p.stream_text for p in sr.points][:5] == app_points[:5]
    assert [p.stream_text for p in sr.points] == app_points


# --- v2 rendering and follow-up points --------------------------------------------------------

import re  # noqa: E402

from app.contract import FOLLOWUP_CAP  # noqa: E402

MARK2 = {'action': 'mark', 'kind': 'word', 'spans': ['beta'], 'style': 'highlight'}
PRIOR = re.compile(r'<assistant_action after=\d+>.*?</assistant_action>\n?', re.S)


def stepped(answers, snapshots, latency=1.0, tools=()):
    """Run a session with `answers` (a list, then idle); returns the run."""
    it = iter(answers)
    sr = SessionRun('s', [], random.Random(0), tools=tools, latency_s=(latency, latency), snapshots=snapshots)
    while sr.next_point() is not None:
        sr.answer(next(it, IDLE))
    return sr


ONE = snaps((0.0, 'alpha beta ', True))


def test_a_legacy_span_answer_is_recorded_in_v2_form_by_default():
    sr = stepped([MARK], ONE)
    assert len(sr.points) == 2
    prior = sr.points[1].stream_text
    assert '"spans": ["beta"]' in prior and '"span":' not in prior


def test_v1_pin_renders_v1_lines_and_makes_no_followups_like_the_app():
    sr = SessionRun('s', [], random.Random(0), latency_s=(1.0, 1.0), snapshots=ONE, version='v1')
    sr.next_point()
    sr.answer(MARK)
    assert sr.next_point() is None and len(sr.points) == 1
    assert '"span": "beta"' in sr._sb.render(10000, version='v1')[0]


def test_a_mark_answer_makes_exactly_one_followup_at_the_finish_time():
    sr = stepped([MARK2], ONE)
    first, follow = sr.points
    assert follow.trigger == 'followup' and follow.t == first.t + 1.0
    assert follow.skipped_ahead == 0 and follow.event_id == first.event_id
    assert PRIOR.search(follow.stream_text) and not PRIOR.search(first.stream_text)
    assert PRIOR.sub('', follow.stream_text) == first.stream_text  # only the new prior-action line differs


def test_two_consecutive_marking_answers_stop_after_the_followup_cap():
    sr = stepped([MARK2] * 5, ONE)
    assert len(sr.points) == 1 + FOLLOWUP_CAP
    assert [p.trigger for p in sr.points[1:]] == ['followup'] * FOLLOWUP_CAP


def test_a_new_snapshot_resets_the_chain():
    s = snaps((0.0, 'alpha beta ', True), (10.0, 'alpha beta gamma ', True))
    sr = stepped([MARK2] * 8, s)
    assert [p.trigger for p in sr.points].count('followup') == 2 * FOLLOWUP_CAP


def test_a_followup_answered_idle_ends_the_chain():
    sr = stepped([MARK2, IDLE, MARK2], ONE)
    assert [p.trigger for p in sr.points] == ['chunk', 'followup']


def test_a_tool_result_resets_the_chain():
    tools = [ToolScript('egypt', 'Cairo', delay_s=1.0)]
    s = snaps((0.0, 'alpha beta ', True))
    answers = [MARK2, MARK2, DELEGATE, MARK2, MARK2, MARK2, MARK2]
    sr = stepped(answers, s, tools=tools)
    trig = [p.trigger for p in sr.points]
    assert trig == ['chunk', 'followup', 'followup', 'tool', 'followup', 'followup']


@pytest.mark.parametrize('action', [
    DELEGATE, {'action': 'skip', 'source': 'lookup_0', 'reason': 'x'},
    {'action': 'respond', 'source': 'lookup_0'}])
def test_non_mark_answers_make_no_followup(action):
    sr = stepped([action], ONE)
    assert all(p.trigger != 'followup' for p in sr.points)


def test_a_mark_without_a_valid_span_makes_no_followup():
    sr = stepped([{'action': 'mark', 'kind': 'word', 'style': 'highlight', 'spans': []}], ONE)
    assert len(sr.points) == 1


def test_dry_points_creates_no_followups():
    sr = SessionRun('s', [], random.Random(0), latency_s=(1.0, 1.0), snapshots=ONE)
    assert all(p.trigger != 'followup' for p in sr.dry_points())


def test_same_seed_and_labeler_with_followups_is_deterministic():
    s = snaps((0.0, 'alpha beta ', True), (10.0, 'alpha beta gamma ', True), (20.0, 'alpha beta gamma delta ', False))

    def once():
        sr = SessionRun('s', [], random.Random(7), snapshots=s)
        n = 0
        while sr.next_point() is not None:
            sr.answer(MARK2 if n % 2 == 0 else IDLE)
            n += 1
        return [(p.index, p.t, p.trigger, p.event_id, p.stream_text, p.action) for p in sr.points]
    a = once()
    assert a == once() and any(x[2] == 'followup' for x in a)


def test_a_mark_answered_while_the_stream_moved_makes_the_regular_decision_not_a_followup():
    s = snaps((0.0, 'alpha beta ', True), (0.5, 'alpha beta gamma ', True))
    sr = stepped([MARK2, IDLE], s, latency=1.0)
    assert [p.trigger for p in sr.points] == ['chunk', 'chunk']  # no extra follow-up point
    assert sr.points[1].skipped_ahead == 0 and PRIOR.search(sr.points[1].stream_text)
    # as in the app, the finished mark spent one count on the regular decision it scheduled
    # (the move before it had reset the count to the cap), so one follow-up remains
    sr = stepped([MARK2] * 6, s, latency=1.0)
    assert [p.trigger for p in sr.points] == ['chunk', 'chunk'] + ['followup'] * (FOLLOWUP_CAP - 1)


# --- final review: canonical prior-action lines (I1) ------------------------------------

def test_recorded_prior_lines_are_canonical_whatever_the_answer_shape():
    s = snaps((0.0, 'alpha beta ', True), (10.0, 'alpha beta gamma ', True), (20.0, 'alpha beta gamma delta ', True))
    scrambled = {'task': 'capital of austria', 'action': 'delegate', 'note': 'x'}
    sr = stepped([scrambled, {'style': 'highlight', 'spans': ['beta'], 'kind': 'word', 'action': 'mark', 'extra': 1}], s)
    lines = [l for p in sr.points for l in PRIOR.findall(p.stream_text)]
    assert any('{"action": "delegate", "task": "capital of austria", "id": "lookup_0"}' in l for l in lines)
    assert any('{"action": "mark", "kind": "word", "spans": ["beta"], "style": "highlight"}' in l for l in lines)
    assert not any('note' in l or 'extra' in l for l in lines)


def test_an_answer_that_is_not_an_action_records_nothing_like_a_failed_live_decision():
    s = snaps((0.0, 'alpha beta ', True), (10.0, 'alpha beta gamma ', True))
    sr = stepped([{'action': 'invalid', 'raw': 'x'}], s)
    assert len(sr.points) == 2 and all('<assistant_action' not in p.stream_text for p in sr.points)


def test_a_restart_keeps_the_prior_mark_and_the_tool_event_in_the_next_point():
    tools = [ToolScript('egypt', 'capital of Egypt: Cairo', delay_s=1.0)]
    s = snaps((0.0, 'alpha beta ', False), (10.0, 'alpha beta gamma ', False), (30.0, 'ALPHA beta gamma ', False))
    # chunk -> mark beta; its follow-up -> delegate; the tool result -> idle; a new chunk; then the early edit restarts
    sr = stepped([MARK2, DELEGATE, IDLE, IDLE, IDLE], s, tools=tools)
    assert [p.trigger for p in sr.points] == ['pause', 'followup', 'tool', 'pause', 'restart']
    last = sr.points[-1].stream_text
    assert sr._sb.restarts == 1
    i_text, i_mark, i_tool = last.index('ALPHA beta gamma'), last.index('"spans": ["beta"]'), last.index('lookup_0')
    assert i_text < i_mark < i_tool
    assert '<assistant_action after=0>' in last and 'tool_id=lookup_0>' in last
    assert '"task": "capital of Egypt", "id": "lookup_0"' in last  # the delegate line is carried too


def test_a_restart_drops_a_carried_mark_whose_word_was_edited_away():
    s = snaps((0.0, 'alpha beta ', False), (10.0, 'alpha beta gamma ', False), (30.0, 'alpha BETX gamma ', False))
    sr = stepped([MARK2], s)
    assert sr._sb.restarts == 1
    assert '<assistant_action' not in sr.points[-1].stream_text
    assert [p.trigger for p in sr.points][-1] == 'restart'


def test_followups_reset_on_a_restart_as_before_carry():
    s = snaps((0.0, 'alpha beta ', True), (10.0, 'alpha beta gamma ', True), (30.0, 'ALPHA beta gamma ', True))
    sr = stepped([MARK2] * 12, s)
    assert sr._sb.restarts == 1
    assert [p.trigger for p in sr.points].count('followup') == 3 * FOLLOWUP_CAP
