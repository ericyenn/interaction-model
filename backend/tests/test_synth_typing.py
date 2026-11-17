import math
import random
import time
from pathlib import Path

from app.synth.typing_sim import (DEFAULT_PROFILE, TypingProfile, calibrated_profile, paste_keystroke, profile_from_traces,
                                  simulate_keystrokes)

FIXTURE = Path(__file__).parent / 'fixtures' / 'synth' / 'trace_small.json'
TEXTS = ['Hello there world.', 'I think the plan is solid, but we should test it twice before shipping to anyone.',
         'one', 'The quick brown fox jumps over the lazy dog and keeps running into the wide open field today.']
CLEAN = TypingProfile(wpm=60, wpm_jitter=0.3, pause_prob=0.2, pause_s=(0.5, 2.0), typo_rate=0, revise_rate=0, edit_back_rate=0)


def sim(text, profile=DEFAULT_PROFILE, seed=0, start=0.0):
    return simulate_keystrokes(text, profile, random.Random(seed), start)


def test_deterministic():
    assert sim(TEXTS[1], seed=5) == sim(TEXTS[1], seed=5)
    assert sim(TEXTS[1], seed=5) != sim(TEXTS[1], seed=6)


def test_ends_with_final_text_for_many_seeds():
    for seed in range(200):
        for t in TEXTS:
            assert sim(t, seed=seed)[-1][1] == t


def test_clean_profile_only_grows():
    for seed in range(30):
        states = [s for _, s in sim(TEXTS[3], CLEAN, seed)]
        assert all(b.startswith(a) and len(b) > len(a) for a, b in zip(states, states[1:]))


def test_typos_leave_non_prefix_states():
    p = TypingProfile(60, 0.3, 0.2, (0.5, 2.0), 0.2, 0, 0)
    seen = any(not TEXTS[3].startswith(s) for seed in range(10) for _, s in sim(TEXTS[3], p, seed))
    assert seen


def test_revisions_and_edit_backs_shrink_text():
    p = TypingProfile(60, 0.3, 0.2, (0.5, 2.0), 0, 0.3, 0.3)
    shrank = False
    for seed in range(10):
        states = [s for _, s in sim(TEXTS[3], p, seed)]
        shrank |= any(len(b) < len(a) for a, b in zip(states, states[1:]))
    assert shrank


def test_gaps_positive_and_start_respected():
    for seed in range(50):
        ks = sim(TEXTS[1], DEFAULT_PROFILE, seed, start=10.0)
        ts = [t for t, _ in ks]
        assert ts[0] > 10.0 and all(b > a for a, b in zip(ts, ts[1:]))


def test_empty_text():
    assert sim('') == []


def test_long_text_is_fast():
    text = ' '.join(['word'] * 3000)
    t0 = time.perf_counter()
    ks = sim(text)
    assert time.perf_counter() - t0 < 2 and ks[-1][1] == text


def test_paste_keystroke():
    assert paste_keystroke('abc', 4.5) == (4.5, 'abc')


def test_profile_from_traces():
    p = profile_from_traces([FIXTURE])
    assert p.wpm > 0
    for v in (p.wpm, p.wpm_jitter, p.pause_prob, p.typo_rate, p.revise_rate, p.edit_back_rate, *p.pause_s):
        assert math.isfinite(v) and v >= 0
    assert p.pause_s[0] <= p.pause_s[1]
    assert 0 <= p.pause_prob <= 1


def test_profile_from_no_traces_is_default():
    assert profile_from_traces([]) == DEFAULT_PROFILE


def test_calibrated_profile_uses_the_traces_in_the_directory(tmp_path, capsys):
    (tmp_path / 'a.json').write_text(FIXTURE.read_text())
    (tmp_path / 'notes.txt').write_text('ignored')
    p = calibrated_profile(tmp_path)
    assert p == profile_from_traces([FIXTURE]) and p != DEFAULT_PROFILE
    assert capsys.readouterr().out == ''


def test_calibrated_profile_falls_back_with_one_note(tmp_path, capsys):
    assert calibrated_profile(tmp_path) == DEFAULT_PROFILE
    assert calibrated_profile(tmp_path / 'missing') == DEFAULT_PROFILE
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and all('default' in line.lower() for line in out)


def test_calibrated_profile_falls_back_on_nonpositive_wpm(tmp_path, capsys, monkeypatch):
    (tmp_path / 'a.json').write_text(FIXTURE.read_text())
    import app.synth.typing_sim as ts
    monkeypatch.setattr(ts, 'profile_from_traces', lambda paths: TypingProfile(0.0, 0.3, 0.1, (1, 2), 0, 0, 0))
    assert calibrated_profile(tmp_path) == DEFAULT_PROFILE
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def _bad_trace_dir(tmp_path, with_valid=True):
    if with_valid:
        (tmp_path / 'good.json').write_text(FIXTURE.read_text())
    (tmp_path / 'notrace.json').write_text('{"a": 1}')
    (tmp_path / 'broken.json').write_text('{"snapshots": [')
    (tmp_path / 'list.json').write_text('[1, 2]')
    (tmp_path / 'empty.json').write_text('{"snapshots": []}')
    (tmp_path / 'one.json').write_text('{"snapshots": [{"t_ms": 0, "text": "a", "typing": true}]}')
    return tmp_path


def test_calibrated_profile_skips_unusable_files_with_one_note(tmp_path, capsys):
    d = _bad_trace_dir(tmp_path)
    assert calibrated_profile(d) == profile_from_traces([FIXTURE])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and 'skipped 5' in out[0]


def test_calibrated_profile_with_only_bad_files_falls_back_to_default(tmp_path, capsys):
    d = _bad_trace_dir(tmp_path, with_valid=False)
    assert calibrated_profile(d) == DEFAULT_PROFILE
    out = capsys.readouterr().out.lower()
    assert 'default' in out
    lines = out.strip().splitlines()
    assert len(lines) == 2 and 'skipped 5' in lines[0] and 'default' in lines[1]  # the skip note, then the default note


# ---------- final review T2: revise loop bounded ----------

def test_a_high_revise_rate_terminates_and_ends_with_the_final_text():
    import signal
    p = TypingProfile(60, 0.3, 0.0, (0.5, 2.0), 0.0, 0.9, 0.0)

    def boom(*_):
        raise TimeoutError('simulate_keystrokes did not terminate')
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(5)
    try:
        for seed in range(20):
            assert sim(TEXTS[3], p, seed)[-1][1] == TEXTS[3]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_calibrated_revise_rate_is_clamped(tmp_path, monkeypatch):
    import json
    import app.synth.typing_sim as ts
    snaps, t, text = [], 0, ''
    for i in range(10):  # every growth is followed by a multi-character deletion: revise rate 1.0 measured
        text += 'word '
        snaps.append({'t_ms': t, 'text': text, 'typing': True}); t += 300
        text = text[:-3]
        snaps.append({'t_ms': t, 'text': text, 'typing': True}); t += 300
    (tmp_path / 'r.json').write_text(json.dumps({'snapshots': snaps}))
    assert profile_from_traces([tmp_path / 'r.json']).revise_rate == ts.MAX_REVISE_RATE == 0.2
    monkeypatch.setattr(ts, 'profile_from_traces', lambda paths: TypingProfile(60, 0.3, 0.1, (1, 2), 0, 0.9, 0))
    assert calibrated_profile(tmp_path).revise_rate == 0.2



def test_pauses_follow_a_lognormal_fitted_to_the_traces(tmp_path):
    import json, math, random
    from app.synth import typing_sim as ts
    snaps, t, text = [], 0, 'a'
    snaps.append({'t_ms': 0, 'text': text, 'typing': True})
    for gap in (300, 2000, 300, 3000, 300, 4000, 300, 300_000, 300):  # pauses 2, 3, 4 s; 300 s away
        t += gap
        text += 'x' if gap == 300 else ' y'
        snaps.append({'t_ms': t, 'text': text, 'typing': True})
    p = tmp_path / 't.json'
    p.write_text(json.dumps({'snapshots': snaps}))
    prof = ts.profile_from_traces([p])
    mu, sigma = prof.pause_log
    assert abs(math.exp(mu) - 24 ** (1 / 3)) < 1e-6  # geometric mean of 2, 3, 4; the 300 s gap is ignored
    rng = random.Random(0)
    draws = [ts.draw_pause(prof, rng) for _ in range(5000)]
    assert all(ts.PAUSE_GAP_S <= d <= ts.PAUSE_CAP_S for d in draws)
    assert set(draws) - {2.0, 3.0, 4.0}  # drawn from the fit, not replayed from the trace
    assert ts.DEFAULT_PROFILE.pause_log is None
