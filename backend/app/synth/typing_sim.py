"""Simulated typing: turns a final text into timed full-text keystroke states.

The output feeds `contract.sample_snapshots`. Typing is word by word with character-level
states, so partial words show up in the samples the way they do in the browser.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import statistics
from dataclasses import dataclass, replace
from pathlib import Path

MIN_GAP_S = 0.01
PAUSE_GAP_S = 1.0  # a growth gap at least this long counts as a pause when calibrating
MAX_PAUSE_S = 60.0  # longer gaps in a trace are treated as time away from the keyboard, not a pause
PAUSE_CAP_S = 30.0  # the longest pause the simulator draws
CHARS_PER_WORD = 5.0
# Each revision deletes 1 to 4 words, so a revise rate near 0.4 or above makes no net progress:
# calibrated profiles are clamped to this, and simulate_keystrokes allows at most one revision per word.
MAX_REVISE_RATE = 0.2
# words deleted by one revision: in 19 real traces, 71% of deletions removed one word or less, 19% two,
# 10% three or more
REVISE_WORD_WEIGHTS = (0.7, 0.2, 0.05, 0.05)
_CHUNK = re.compile(r'\S+\s*|\s+')
_LETTERS = 'abcdefghijklmnopqrstuvwxyz'


@dataclass
class TypingProfile:
    wpm: float
    wpm_jitter: float  # sigma of the lognormal multiplier on per-word time
    pause_prob: float  # chance of a pause before a word
    pause_s: tuple[float, float]
    typo_rate: float  # per word
    revise_rate: float  # per word: delete 1 to 4 trailing words and retype
    edit_back_rate: float  # per word: change a word earlier than the latest 3
    # lognormal fitted to the measured pause lengths of real traces (mu, sigma of log seconds); when
    # set, each pause is drawn from it, clipped to [PAUSE_GAP_S, PAUSE_CAP_S], instead of uniformly
    # from pause_s: typical pauses near the person's average, long ones possible but rare
    pause_log: tuple[float, float] | None = None


DEFAULT_PROFILE = TypingProfile(wpm=45.0, wpm_jitter=0.35, pause_prob=0.12, pause_s=(0.8, 3.5),
                                typo_rate=0.04, revise_rate=0.03, edit_back_rate=0.01)


def paste_keystroke(text: str, at: float) -> tuple[float, str]:
    return (at, text)


def _wrong_char(rng: random.Random, c: str) -> str:
    w = rng.choice(_LETTERS)
    return w if w != c.lower() else ('q' if w != 'q' else 'z')


def fit_pauses(pauses: list[float]) -> tuple[float, float] | None:
    """(mu, sigma) of log pause seconds; None with fewer than 3 pauses (too few to fit)."""
    if len(pauses) < 3:
        return None
    logs = [math.log(x) for x in pauses]
    return statistics.fmean(logs), statistics.pstdev(logs)


def draw_pause(profile: TypingProfile, rng: random.Random) -> float:
    if profile.pause_log is None:
        return rng.uniform(*profile.pause_s)
    mu, sigma = profile.pause_log
    return min(max(rng.lognormvariate(mu, sigma), PAUSE_GAP_S), PAUSE_CAP_S)


def simulate_keystrokes(final_text: str, profile: TypingProfile, rng: random.Random,
                        start: float = 0.0) -> list[tuple[float, str]]:
    if not final_text:
        return []
    chunks = _CHUNK.findall(final_text)
    out: list[tuple[float, str]] = []
    t = start
    word_s = 60.0 / max(profile.wpm, 1.0)

    def emit(state: str, gap: float) -> None:
        nonlocal t
        t += max(gap, MIN_GAP_S)
        out.append((t, state))

    def type_chunk(prefix: str, chunk: str, with_typo: bool) -> str:
        per_char = word_s * rng.lognormvariate(0.0, max(profile.wpm_jitter, 0.0)) / max(len(chunk), 1)
        typo_at = rng.randrange(len(chunk)) if with_typo and any(c.isalpha() for c in chunk) else -1
        cur = prefix
        for k, c in enumerate(chunk):
            if k == typo_at and c.isalpha():
                emit(cur + _wrong_char(rng, c), per_char * rng.uniform(0.6, 1.4))
                emit(cur, per_char * rng.uniform(1.5, 3.0))  # notice and backspace
            cur += c
            emit(cur, per_char * rng.uniform(0.6, 1.4))
        return cur

    done = ''  # text of chunks typed so far
    lens: list[int] = []  # cumulative end offsets of typed chunks
    revisions_left = len(chunks)  # bounds the revision loop whatever the profile's revise_rate
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if i > 0 and rng.random() < profile.pause_prob:
            t += draw_pause(profile, rng)
        done = type_chunk(done, chunk, rng.random() < profile.typo_rate)
        lens.append(len(done))
        i += 1
        if i >= 2 and revisions_left > 0 and rng.random() < profile.revise_rate:
            revisions_left -= 1
            k = min(rng.choices((1, 2, 3, 4), weights=REVISE_WORD_WEIGHTS)[0], i)
            for _ in range(k):  # delete trailing words one at a time
                lens.pop()
                done = done[:lens[-1]] if lens else ''
                emit(done, rng.uniform(0.15, 0.4))
            t += rng.uniform(0.2, 0.8)
            i -= k
        elif i >= 5 and rng.random() < profile.edit_back_rate:
            j = rng.randrange(0, i - 3)
            lo = lens[j - 1] if j else 0
            word = done[lo:lens[j]]
            core = word.rstrip()
            if len(core) >= 2:
                cut = lo + rng.randrange(len(core))
                emit(done[:cut] + done[cut + 1:], rng.uniform(0.8, 2.0))  # jump back, change
                t += rng.uniform(0.3, 1.0)
                emit(done, rng.uniform(0.3, 1.0))  # fix and return to the end
    if not out or out[-1][1] != final_text:
        emit(final_text, MIN_GAP_S)
    return out


def profile_from_traces(trace_paths: list[Path]) -> TypingProfile:
    """Calibrate from `/trace` exports: wpm from snapshot growth, pause gaps, backspace rates."""
    chars = typing_s = 0.0
    growth = typos = revises = edits = 0
    pauses: list[float] = []
    logs: list[float] = []
    for path in trace_paths:
        snaps = json.loads(Path(path).read_text())['snapshots']
        for a, b in zip(snaps, snaps[1:]):
            dt = (b['t_ms'] - a['t_ms']) / 1000.0
            x, y = a['text'], b['text']
            if dt <= 0 or x == y:
                continue
            if len(y) > len(x):
                growth += 1
                if dt > MAX_PAUSE_S:
                    continue  # away from the keyboard: neither a pause nor typing speed
                if dt >= PAUSE_GAP_S:
                    pauses.append(dt)
                else:
                    chars += len(y) - len(x)
                    typing_s += dt
                    logs.append(math.log(dt / (len(y) - len(x))))
            elif y == x[:len(y)]:
                if len(x) - len(y) == 1:
                    typos += 1
                else:
                    revises += 1
            elif len(x[len(os.path.commonprefix([x, y])):].split()) <= 2:
                typos += 1  # a fix inside the last word or two, seen across one sample: not an edit further back
            else:
                edits += 1
    if growth == 0 or typing_s <= 0:
        return DEFAULT_PROFILE
    d = DEFAULT_PROFILE
    wpm = (chars / CHARS_PER_WORD) / (typing_s / 60.0) if chars else d.wpm
    jitter = statistics.pstdev(logs) if len(logs) >= 2 else d.wpm_jitter
    pause_s = (min(pauses), max(pauses)) if pauses else d.pause_s
    return TypingProfile(wpm=wpm if wpm > 0 else d.wpm, wpm_jitter=jitter,
                         pause_prob=min(len(pauses) / growth, 1.0), pause_s=pause_s,
                         pause_log=fit_pauses(pauses),
                         typo_rate=min(typos / growth, 1.0), revise_rate=min(revises / growth, MAX_REVISE_RATE),
                         edit_back_rate=min(edits / growth, 1.0))


def _usable_trace(path: Path) -> bool:
    """A `/trace` export with a list of at least 2 snapshots, each carrying `t_ms` and `text`."""
    try:
        snaps = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    snaps = snaps.get('snapshots') if isinstance(snaps, dict) else None
    return (isinstance(snaps, list) and len(snaps) >= 2
            and all(isinstance(x, dict) and isinstance(x.get('t_ms'), (int, float)) and isinstance(x.get('text'), str)
                    for x in snaps))


def calibrated_profile(trace_dir: Path) -> TypingProfile:
    """The profile measured from the usable `*.json` traces in `trace_dir`. Files that do not parse,
    are not traces or hold fewer than 2 snapshots are skipped (one note says how many);
    `DEFAULT_PROFILE` (with one printed note) when nothing usable remains or the measured wpm is not positive."""
    found = sorted(Path(trace_dir).glob('*.json')) if Path(trace_dir).is_dir() else []
    paths = [p for p in found if _usable_trace(p)]
    if len(paths) < len(found):
        print(f'typing profile: skipped {len(found) - len(paths)} unusable trace files in {trace_dir}')
    if not paths:
        print(f'typing profile: no usable traces in {trace_dir}, using the default profile')
        return DEFAULT_PROFILE
    profile = profile_from_traces(paths)
    if not profile.wpm > 0:
        print(f'typing profile: traces in {trace_dir} gave no positive wpm, using the default profile')
        return DEFAULT_PROFILE
    return replace(profile, revise_rate=min(profile.revise_rate, MAX_REVISE_RATE))
