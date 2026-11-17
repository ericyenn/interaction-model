from app import contract
from app.contract import contract_fingerprint, whole_words
from app.stream import StreamBuilder


def builder():
    t = [0.0]
    return StreamBuilder(now=lambda: t[0]), t


def events(sb):
    return sb.to_json()['events']


def test_whole_words_cuts_only_the_unfinished_tail():
    assert whole_words('alpha beta gam') == 'alpha beta'
    assert whole_words('alpha beta ') == 'alpha beta '
    assert whole_words('') == ''
    assert whole_words('one\nfour') == 'one'
    assert whole_words('ok 😀') == 'ok'
    assert whole_words('x\t') == 'x\t'


def test_fingerprint_is_stable_and_changes_with_constants(monkeypatch):
    first = contract_fingerprint()
    assert first == contract_fingerprint()
    assert len(first) == 64
    monkeypatch.setattr(contract, 'SAMPLE_PAUSE_MS', contract.SAMPLE_PAUSE_MS + 1)
    assert contract_fingerprint() != first


def test_partial_last_word_is_held_back_while_typing():
    sb, _ = builder()
    assert sb.observe_snapshot('alpha beta gam', True) is True
    assert [e['text'] for e in events(sb)] == ['alpha beta']


def test_pause_sample_includes_the_last_word_and_adds_one_paused_event():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta gam', True)
    assert sb.observe_snapshot('alpha beta gamma', False) is True
    evs = events(sb)
    assert any('gamma' in e['text'] for e in evs)
    assert [e['state'] for e in evs].count('paused') == 1
    n = len(evs)
    assert sb.observe_snapshot('alpha beta gamma', False) is False
    assert len(events(sb)) == n


def test_new_whole_words_make_one_active_chunk_per_sample():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta ', True)
    sb.observe_snapshot('alpha beta gamma delta ', True)
    sb.observe_snapshot('alpha beta gamma delta eps zeta ', True)
    assert [e['text'] for e in events(sb)] == ['alpha beta', 'gamma delta', 'eps zeta']
    assert all(e['state'] == 'active' and not e['revised'] for e in events(sb))


def test_backspace_inside_last_chunk_is_a_revision_at_the_pause():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta gamma', False)
    before = len(events(sb))
    assert sb.observe_snapshot('alpha beta gam', True) is False
    assert len(events(sb)) == before
    assert sb.observe_snapshot('alpha beta gam', False) is True
    revised = [e for e in events(sb) if e['revised']]
    assert len(revised) == 1
    assert revised[0]['text'] == 'alpha beta gam'


def test_edit_before_latest_chunk_restarts():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta ', True)
    sb.observe_snapshot('alpha beta gamma delta ', True)
    assert sb.observe_snapshot('alphX beta gamma delta ', False) is True
    assert sb.restarts == 1
    users = [e for e in events(sb) if e['source'] == 'user' and e['state'] == 'active']
    assert len(users) == 1
    assert users[0]['text'] == 'alphX beta gamma delta'


def test_whole_text_deleted_restarts_to_empty():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta ', True)
    sb.observe_snapshot('', False)
    assert sb.restarts == 1
    assert events(sb) == []


def test_large_paste_is_one_chunk():
    sb, _ = builder()
    sb.observe_snapshot('alpha ', True)
    paste = 'alpha ' + ' '.join(f'w{i}' for i in range(300)) + ' '
    sb.observe_snapshot(paste, True)
    evs = events(sb)
    assert len(evs) == 2
    assert evs[1]['text'].count('w') == 300


def test_unchanged_snapshot_returns_false():
    sb, _ = builder()
    sb.observe_snapshot('alpha beta ', True)
    assert sb.observe_snapshot('alpha beta ', True) is False
    assert sb.observe_snapshot('alpha beta gam', True) is False


def sampled(sb, t, samples):
    """(clock time, text, typing) samples, each stamped with its sample time."""
    for at, text, typing in samples:
        t[0] = at
        sb.observe_snapshot(text, typing, at=at)


HELLO_WORLD = [  # "hello world", a key every 150 ms: samples at .35/1.0/1.65, pause at 3.3
    (0.35, 'hel', True), (1.0, 'hello wo', True), (1.65, 'hello world', True), (3.3, 'hello world', False)]


def test_pause_that_brings_in_the_held_word_carries_the_quiet_time():
    sb, t = builder()
    sampled(sb, t, HELLO_WORLD)
    assert [(e['text'], e['state'], e['t_ms']) for e in events(sb)] == [
        ('hello', 'active', 0), ('world', 'active', 650), ('', 'paused', 1650)]


def test_held_word_is_never_stamped_before_the_latest_event():
    sb, t = builder()
    sampled(sb, t, HELLO_WORLD[:3])
    t[0] = 2.5
    sb.add_tool_result('lookup_0', 'a fact')
    sampled(sb, t, HELLO_WORLD[3:])
    assert [(e['text'], e['t_ms']) for e in events(sb)] == [
        ('hello', 0), ('a fact', 1500), ('world', 0), ('', 800)]


def test_a_restore_resumes_at_the_restore_time_and_forgets_the_change_time():
    sb, t = builder()
    sampled(sb, t, HELLO_WORLD[:3])
    restored = StreamBuilder.from_json(sb.to_json(), now=lambda: t[0], at=2.0)
    assert restored.to_json()['changed_at'] is None
    sampled(restored, t, HELLO_WORLD[3:])
    sampled(sb, t, HELLO_WORLD[3:])
    assert [(e['text'], e['state']) for e in events(restored)] == [(e['text'], e['state']) for e in events(sb)]
    # The held word comes in at the pause sample (3.3), measured from the restore (2.0): no
    # pre-restore change time is used, so this one pause carries no quiet time.
    assert [(e['text'], e['t_ms']) for e in events(restored)][-2:] == [('world', 1300), ('', 0)]


def test_resume_matches_a_restore():
    sb, t = builder()
    sampled(sb, t, HELLO_WORLD[:3])
    restored = StreamBuilder.from_json(sb.to_json(), now=lambda: 1e9, at=2.0)
    sb.resume(2.0)
    assert sb.to_json() == restored.to_json()
    sampled(sb, t, HELLO_WORLD[3:])
    sampled(restored, t, HELLO_WORLD[3:])
    assert sb.render(10**9) == restored.render(10**9)


def test_stream_json_without_the_sample_fields_still_loads():
    sb, t = builder()
    sampled(sb, t, HELLO_WORLD[:2])
    data = sb.to_json()
    for key in ('sampled', 'changed_at'):
        data.pop(key, None)
    restored = StreamBuilder.from_json(data, now=lambda: t[0])
    sampled(restored, t, HELLO_WORLD[2:])
    assert [e['text'] for e in events(restored)] == ['hello', 'world', '']


def test_replayed_pause_and_tool_events_use_the_given_times_not_the_builder_clock():
    # Plan 2 replays samples with `at` set to simulated time; the builder's own clock is
    # never consulted, so a far-off default clock cannot leak into any event time.
    sb = StreamBuilder(now=lambda: 1e9)
    sb.observe_snapshot('underline the ', True, at=.35)
    sb.observe_snapshot('underline the dates.', True, at=1.0)  # 'dates.' is held back
    sb.observe_snapshot('underline the dates.', False, at=3.15)
    sb.add_tool_result('lookup_0', 'a fact', at=3.5)
    assert [(e['text'], e['state'], e['t_ms']) for e in events(sb)] == [
        ('underline the', 'active', 0), ('dates.', 'active', 650), ('', 'paused', 2150), ('a fact', 'active', 350)]


def test_observe_stamps_the_paused_event_with_pause_at():
    sb = StreamBuilder(now=lambda: 1e9)
    sb.observe('alpha beta', True, at=1.0)
    sb.observe('alpha beta', False, pause_at=2.8)
    assert [e['t_ms'] for e in events(sb)] == [0, 1800]


def test_rules_revision_is_part_of_the_fingerprint(monkeypatch):
    # The render rule for prior actions changed (kept on trim), so the old fingerprint is retired.
    assert contract.RULES_REVISION == 6  # 6: a mark never lands on a quoted mention or inside a longer word
    first = contract_fingerprint()
    assert first != 'aca7ee9f2bf6f084023eff2e95aba8925a21209dcb8c300c5a5ed8cfd62a16c9'
    monkeypatch.setattr(contract, 'RULES_REVISION', 7)
    assert contract_fingerprint() != first


# ---- sampling clock (mirrors frontend/src/__tests__/sampler.test.ts) ----

from app.contract import Snapshot, sample_snapshots


def ks(times_ms, text=lambda i: 'k' * (i + 1)):
    return [(t / 1000, text(i)) for i, t in enumerate(times_ms)]


def pairs(snaps):
    return [(s.at, s.typing) for s in snaps]


def test_sample_empty_list():
    assert sample_snapshots([]) == []


def test_sample_two_keystrokes():
    assert sample_snapshots([(0.0, 'a'), (0.1, 'ab')]) == [
        Snapshot(0.35, 'ab', True), Snapshot(1.9, 'ab', False)]


def test_sample_snapshot_is_frozen():
    import dataclasses
    import pytest
    with pytest.raises(dataclasses.FrozenInstanceError):
        Snapshot(0.35, 'a', True).at = 1.0


def test_first_sample_is_350ms_after_the_first_edit():
    assert pairs(sample_snapshots([(0.0, 'a')])) == [(0.35, True), (1.8, False)]


def test_samples_every_650ms_only_while_edits_continue():
    snaps = sample_snapshots(ks(range(0, 2001, 100)))
    assert pairs(snaps) == [(0.35, True), (1.0, True), (1.65, True), (2.3, True), (3.8, False)]
    # the text sent is the latest full text at sample time
    assert [s.text for s in snaps[:4]] == ['k' * 4, 'k' * 10, 'k' * 17, 'k' * 21]


def test_pause_sample_fires_once_1800ms_after_the_last_edit():
    snaps = sample_snapshots(ks(range(0, 2001, 100)))
    assert [s.at for s in snaps if not s.typing] == [3.8]
    assert snaps[-1] == Snapshot(3.8, 'k' * 21, False)


def test_new_burst_after_a_pause_restarts_at_350ms():
    snaps = sample_snapshots([(0.0, 'a'), (5.0, 'ab')])
    assert pairs(snaps) == [(0.35, True), (1.8, False), (5.35, True), (6.8, False)]
    assert snaps[2].text == 'ab' and snaps[0].text == 'a'


def test_no_typing_send_without_new_edits_between_ticks():
    snaps = sample_snapshots([(0.0, 'a'), (1.2, 'ab')])
    assert pairs(snaps) == [(0.35, True), (1.65, True), (3.0, False)]


def test_lone_edit_after_a_pause_still_gets_its_own_pause_sample():
    # a delete-only edit, or one restoring the last sampled text, is still an edit
    snaps = sample_snapshots([(0.0, 'a'), (4.0, '')])
    assert pairs(snaps) == [(0.35, True), (1.8, False), (4.35, True), (5.8, False)]
    snaps = sample_snapshots([(0.0, 'a'), (4.0, 'a')])
    assert snaps[2:] == [Snapshot(4.35, 'a', True), Snapshot(5.8, 'a', False)]


def test_every_edit_pushes_the_pause_sample_back():
    snaps = sample_snapshots([(0.0, 'a'), (1.7, 'ab')])
    assert pairs(snaps) == [(0.35, True), (2.3, True), (3.5, False)]


def test_keystroke_at_a_tick_instant_is_not_in_that_tick():
    # the browser fires the due timer before the edit lands
    snaps = sample_snapshots([(0.0, 'a'), (0.35, 'ab')])
    assert snaps[0] == Snapshot(0.35, 'a', True)
    assert snaps[1] == Snapshot(1.0, 'ab', True)


def test_keystroke_at_the_pause_instant_starts_a_new_burst():
    snaps = sample_snapshots([(0.0, 'a'), (1.8, 'ab')])
    assert pairs(snaps) == [(0.35, True), (1.8, False), (2.15, True), (3.6, False)]


def test_no_two_typing_samples_without_an_edit_between():
    snaps = sample_snapshots(ks([0, 50, 400, 410, 3000, 3100]))
    typing = [s for s in snaps if s.typing]
    edit_ms = [0, 50, 400, 410, 3000, 3100]
    for a, b in zip(typing, typing[1:]):
        assert any(a.at * 1000 <= e < b.at * 1000 for e in edit_ms)


def v20_fingerprint():
    """The v2.0 fingerprint, recomputed from the v2.0 constants and the vendored (v1) prompt."""
    import hashlib, json
    from app import model_schema
    payload = {'contract_version': 'v2.0', 'sample_first_ms': 350, 'sample_typing_ms': 650,
               'sample_pause_ms': 1800, 'prompt_cap_tokens': 3000, 'pin_first_events': 3,
               'rules_revision': 2, 'system_prompt': model_schema.SYSTEM_PROMPT}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


def test_v20_recompute_matches_the_recorded_hash():
    assert v20_fingerprint() == 'eb353b57a1ea8621169209b6d94a43996c963b7aabf378abfce0f4482f097d88'


def test_v21_contract_constants_and_fingerprint():
    assert contract.CONTRACT_VERSION == 'v2.1'
    assert contract.RULES_REVISION == 6
    assert contract.FOLLOWUP_CAP == 2
    old_v20 = v20_fingerprint()
    first = contract_fingerprint()
    assert first != old_v20
    contract.FOLLOWUP_CAP, saved = 3, contract.FOLLOWUP_CAP
    try:
        assert contract_fingerprint() != first
    finally:
        contract.FOLLOWUP_CAP = saved
    assert contract_fingerprint() == first


def test_fingerprint_covers_the_v2_prompt(monkeypatch):
    first = contract_fingerprint()
    monkeypatch.setattr(contract, 'SYSTEM_PROMPT_V2', contract.SYSTEM_PROMPT_V2 + ' ')
    assert contract_fingerprint() != first
