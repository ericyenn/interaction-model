"""The input contract: what the app sends the model, shared by every producer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .schema import SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V3

CONTRACT_VERSION = 'v2.1'
SAMPLE_FIRST_MS = 350
SAMPLE_TYPING_MS = 650
SAMPLE_PAUSE_MS = 1800
PROMPT_CAP_TOKENS = 3000
PIN_FIRST_EVENTS = 3
# Bumped when a rule that shapes the prompt changes without a constant changing.
# 2: prior actions are kept when the window drops their event (stream._render).
# 3: v2.1 multi-span marks, follow-up decisions (FOLLOWUP_CAP), v2 prompt.
# 4: a restart keeps tool events and prior actions (marks filtered against the new text).
# 5: a mark never lands on a quoted mention of its target (schema.is_quoted_mention).
# 6: nor inside a longer word (schema.is_landing_place): `just` skips `adjust`.
RULES_REVISION = 6
# Most mark follow-up decisions in a row on an unchanged stream.
FOLLOWUP_CAP = 2


def whole_words(text: str) -> str:
    """Drop an unfinished last word. Text ending in whitespace (or empty) is unchanged."""
    if not text or text[-1].isspace():
        return text
    i = len(text)
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    return text[:i].rstrip()


def contract_fingerprint(version: str = 'v2') -> str:
    """The app contract's fingerprint (v2, the default) or the v3 training contract's."""
    if version not in ('v2', 'v3', 'v4'):
        raise ValueError(f'no contract fingerprint for prompt version {version!r}')
    payload = {
        'contract_version': CONTRACT_VERSION,
        'sample_first_ms': SAMPLE_FIRST_MS,
        'sample_typing_ms': SAMPLE_TYPING_MS,
        'sample_pause_ms': SAMPLE_PAUSE_MS,
        'prompt_cap_tokens': PROMPT_CAP_TOKENS,
        'pin_first_events': PIN_FIRST_EVENTS,
        'rules_revision': RULES_REVISION,
        'followup_cap': FOLLOWUP_CAP,
        'system_prompt': SYSTEM_PROMPT_V2,
    }
    if version == 'v3':
        payload = {**payload, 'system_prompt': SYSTEM_PROMPT_V3, 'prompt_version': 'v3'}
    if version == 'v4':
        from .schema import SYSTEM_PROMPT_V4
        payload = {**payload, 'system_prompt': SYSTEM_PROMPT_V4, 'prompt_version': 'v4'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    at: float  # seconds
    text: str
    typing: bool


def sample_snapshots(keystrokes: list[tuple[float, str]]) -> list[Snapshot]:
    """The samples the browser sends for keystrokes `(t_seconds, full_text_after_edit)`.

    Mirrors createSampler in frontend/src/sampler.ts: the first typing sample fires
    SAMPLE_FIRST_MS after the first edit of a burst, then every SAMPLE_TYPING_MS after the
    previous tick (a tick sends only if there was an edit since the last send); one
    typing=False sample fires SAMPLE_PAUSE_MS after the last edit. A timer due at the same
    instant as a keystroke fires before the keystroke lands; on a tie the pause fires first.
    """
    out: list[Snapshot] = []
    tick: int | None = None
    pause: int | None = None
    dirty = False
    text = ''

    def fire_until(limit: int | None) -> None:
        nonlocal tick, pause, dirty
        while True:
            due = [x for x in (pause, tick) if x is not None]
            if not due:
                return
            nxt = min(due)
            if limit is not None and nxt > limit:
                return
            if pause is not None and nxt == pause:
                tick = pause = None
                dirty = False
                out.append(Snapshot(nxt / 1000, text, False))
            else:
                tick = nxt + SAMPLE_TYPING_MS
                if dirty:
                    dirty = False
                    out.append(Snapshot(nxt / 1000, text, True))

    for t, full_text in keystrokes:
        ms = round(t * 1000)
        fire_until(ms)
        text = full_text
        dirty = True
        if tick is None:
            tick = ms + SAMPLE_FIRST_MS
        pause = ms + SAMPLE_PAUSE_MS
    fire_until(None)
    return out
