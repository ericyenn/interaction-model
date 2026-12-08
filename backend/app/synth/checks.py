"""Deterministic checks on a labeled decision point (stream text + proposed action).

Pure functions; no I/O. The stream is parsed from its rendered text (the format in
`app.model_schema`): `<stream_event>` blocks, `<assistant_action>` lines and the final
`<current_text>` block.
"""

from __future__ import annotations

import json
import re

from ..schema import (ACTIONS_V3, ACTIONS_V4, CANONICAL_FIELDS_V3, CANONICAL_FIELDS_V4, EMOTIONS, MAX_BACKCHANNEL_WORDS, MAX_SPANS, PREDICT_MARKER, REQUIRED_KEYS_V3, REQUIRED_KEYS_V4, assign_occurrences, mark_spans, valid_backchannel)

MIN_QUERY_WORDS = 3  # a lookup query must stand on its own (a later small-model backend reads it as a question)
MAX_REPLY_CHARS = 300  # a respond's reply text
_TOOL_TEXT = re.compile(r'<stream_event [^>\n]*source=tool[^>\n]*tool_id=(?P<id>[^\s>]+)[^>\n]*>\n(?P<text>.*?)\n</stream_event>',
                        re.DOTALL)
_NUMBER = re.compile(r'\d[\d,.]*\d|\d')
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_COMMON = frozenset('''i i'm i've i'd i'll ok okay oh yep yes yeah no nope hey hi quick heads also so and but the a an it
it's its that this these those there here just yes sure great nice cool also note fyi btw'''.split())

_ITEM = re.compile(
    r'<stream_event index=(?P<index>\d+) t\+\d+ms source=(?P<source>\w+) state=(?P<state>\w+) '
    r'revised=\w+(?: tool_id=(?P<tool_id>[^\s>]+)(?: status=\S+?)?)?>\n.*?\n</stream_event>'
    r'|<assistant_action after=\d+>(?P<action>.*?)</assistant_action>',
    re.DOTALL)
_OPEN, _CLOSE = '\n<current_text>\n', f'\n</current_text>\n{PREDICT_MARKER}'


def current_text_of(stream_text: str) -> str:
    """The text of the last `<current_text>` block ('' when the stream has none)."""
    end = stream_text.rfind(_CLOSE)
    start = stream_text.rfind(_OPEN, 0, end if end >= 0 else len(stream_text))
    if start < 0:
        return ''
    body = stream_text[start + len(_OPEN):end] if end >= 0 else stream_text[start + len(_OPEN):]
    return body


def _before_current_text(stream_text: str) -> str:
    """The stream up to the last `<current_text>` block: user text there cannot spoof an event or prior action."""
    end = stream_text.rfind(_CLOSE)
    start = stream_text.rfind(_OPEN, 0, end if end >= 0 else len(stream_text))
    return stream_text[:start] if start >= 0 else stream_text


def _parse(stream_text: str) -> tuple[list[dict], list[dict]]:
    """(events, prior actions) in stream order; events are dicts with source, state, tool_id."""
    events, actions = [], []
    for m in _ITEM.finditer(stream_text):
        if m.group('action') is not None:
            try:
                obj = json.loads(m.group('action'))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                actions.append(obj)
        else:
            events.append({'source': m.group('source'), 'state': m.group('state'), 'tool_id': m.group('tool_id')})
    return events, actions


def _nonempty_str(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


_USER_EVENT = re.compile(r'<stream_event index=(?P<index>\d+) t\+\d+ms source=user state=(?P<state>\w+) revised=\w+>\n'
                         r'(?P<text>.*?)\n</stream_event>', re.DOTALL)
_PRIOR_LINE = re.compile(r'<assistant_action after=(?P<after>\d+)>(?P<action>.*?)</assistant_action>', re.DOTALL)
_BOUNDARY_END = re.compile(r'[.!?;:\u2026]["\'\u201d\u2019)\]]*$')


_COMMA_END = re.compile(r',["\'\u201d\u2019)\]]*$')


def at_boundary(stream_text: str, commas: bool = False) -> bool:
    """The latest user event ends a clause, sentence or line, or is a pause (v4: where a reaction may land);
    with `commas`, a chunk ending in a comma counts too (the DPO round's ask points)."""
    users = list(_USER_EVENT.finditer(_before_current_text(stream_text)))
    if not users:
        return False
    last = users[-1]
    if last.group('state') == 'paused':
        return True
    raw = last.group('text')
    current = current_text_of(stream_text)
    return bool(_BOUNDARY_END.search(raw.rstrip())) or current.endswith('\n') or raw.endswith('\n') \
        or (commas and bool(_COMMA_END.search(raw.rstrip())))


def _last_backchannel(stream_text: str) -> tuple[int, dict] | None:
    found = None
    for m in _PRIOR_LINE.finditer(_before_current_text(stream_text)):
        try:
            a = json.loads(m.group('action'))
        except json.JSONDecodeError:
            continue
        if a.get('action') == 'backchannel':
            found = (int(m.group('after')), a)
    return found


def _check_backchannel(action: dict, stream_text: str, rules: str = 'v4') -> list[str]:
    if not valid_backchannel(action):
        return [f'backchannel needs emotion in {", ".join(EMOTIONS)}, an integer level 2 or 3 (level 1 moments are idle), and a text of 1 to '
                f'{MAX_BACKCHANNEL_WORDS} words']
    problems = []
    if rules != 'dpo' and not at_boundary(stream_text):  # the DPO round lets a reaction land mid-sentence
        problems.append('backchannel only at a boundary (the latest chunk ends a clause or sentence) or a pause; '
                        'this point is mid-clause: idle')
    last = _last_backchannel(stream_text)
    if last is not None:
        after, prev = last
        if prev.get('emotion') == action.get('emotion') and not (isinstance(prev.get('level'), int)
                                                                 and action['level'] > prev['level']):
            problems.append('repeat: same emotion as the last reaction without a higher level')
    return problems


def check_point(stream_text: str, action: dict, version: str = 'v3', rules: str = '') -> list[str]:
    """Problems with `action` as the label for `stream_text` (v3 or v4 rules; `rules='dpo'` for the DPO round's
    timing rules); an empty list means it is valid."""
    if not isinstance(action, dict):
        return ['action is not an object']
    kind = action.get('action')
    names, required, fields = ((ACTIONS_V4, REQUIRED_KEYS_V4, CANONICAL_FIELDS_V4) if version == 'v4'
                               else (ACTIONS_V3, REQUIRED_KEYS_V3, CANONICAL_FIELDS_V3))
    if kind not in names:
        return [f'unknown action {kind!r}']
    missing = [k for k in required[kind] if k not in action]
    if missing:
        return [f'{kind} is missing keys: {", ".join(missing)}']
    events, prior = _parse(_before_current_text(stream_text))
    text = current_text_of(stream_text)
    problems: list[str] = []
    allowed = set(fields[kind]) | ({'span'} if kind == 'mark' else set())  # legacy single span
    extras = sorted(set(action) - allowed)
    if extras:
        problems.append(f'{kind} has extra keys: {", ".join(extras)} (remove them)')
    if kind == 'backchannel':
        problems += _check_backchannel(action, stream_text, rules)
    elif kind == 'mark':
        problems += _check_mark(action, text, prior)
    elif kind == 'delegate':
        task = action.get('task')
        if not _nonempty_str(task):
            problems.append('delegate needs a non-empty task')
        elif len(task.split()) < MIN_QUERY_WORDS:
            problems.append(f'delegate task needs at least {MIN_QUERY_WORDS} words: a self-contained request, not a keyword')
    elif kind in ('skip', 'respond'):
        problems += _check_source(action, events, prior)
        if kind == 'skip' and not _nonempty_str(action.get('reason')):
            problems.append('skip needs a non-empty reason')
        if kind == 'respond':
            problems += _check_reply(action, stream_text, text)
    return problems


def tool_results(stream_text: str) -> dict[str, str]:
    """tool_id -> result text, for the tool events before the current text."""
    return {m.group('id'): m.group('text') for m in _TOOL_TEXT.finditer(_before_current_text(stream_text))}


def ungrounded_terms(reply: str, result: str, user_text: str) -> list[str]:
    """Numbers and capitalized names in `reply` found in neither `result` nor `user_text` (case-insensitive;
    commas in numbers ignored). Sentence-initial words and common words are not names."""
    source = (result + ' ' + user_text).lower()
    flat = source.replace(',', '')
    out = []
    for m in _NUMBER.finditer(reply):
        if m.group().replace(',', '') not in flat:
            out.append(m.group())
    for sentence in re.split(r'(?<=[.!?:;])\s+|\n', reply):
        words = list(_WORD.finditer(sentence))
        for w in words[1:]:
            word = w.group()
            if word[0].isupper() and word.lower() not in _COMMON and word.lower() not in source:
                out.append(word)
    return out


def _check_reply(action: dict, stream_text: str, user_text: str) -> list[str]:
    reply = action.get('text')
    if not _nonempty_str(reply):
        return ['respond needs a non-empty text (the reply to the user)']
    problems = []
    if len(reply) > MAX_REPLY_CHARS:
        problems.append(f'respond text is {len(reply)} characters; keep the reply under {MAX_REPLY_CHARS}')
    bad = ungrounded_terms(reply, tool_results(stream_text).get(action.get('source'), ''), user_text)
    if bad:
        problems.append('respond text has ungrounded terms (not in the result or the user text): ' + ', '.join(bad))
    return problems


def _check_source(action: dict, events: list[dict], prior: list[dict]) -> list[str]:
    """A skip or respond must name an open delegate: issued earlier (its prior line carries the id), not yet
    skipped or responded. A respond also needs that delegate's result to have arrived."""
    src = action.get('source')
    if not _nonempty_str(src):
        return [f'{action["action"]} needs a non-empty source (a delegate id such as lookup_0)']
    issued = {a.get('id') for a in prior if a.get('action') == 'delegate'}
    if src not in issued:
        return [f'source {src!r} is not the id of an earlier delegate in the stream']
    if any(a.get('action') in ('skip', 'respond') and a.get('source') == src for a in prior):
        return [f'delegate {src!r} was already skipped or responded to']
    arrived = {e['tool_id'] for e in events if e['source'] == 'tool'}
    if action['action'] == 'respond' and src not in arrived:
        return [f'respond to {src!r} before its result has arrived']
    return []


def _prior_ranges(text: str, prior: list[dict]) -> list[tuple[int, int]]:
    """Ranges taken by the stream's earlier mark lines, replayed in order (v2 `spans` or legacy `span`).

    Same assignment as the app, so a prior mark whose text is gone simply takes nothing.
    """
    taken: list[tuple[int, int]] = []
    for p in prior:
        spans = mark_spans(p)
        taken += [r for r in assign_occurrences(text, taken, spans) if r is not None]
    return taken


def _check_mark(action: dict, text: str, prior: list[dict]) -> list[str]:
    problems: list[str] = []
    if not _nonempty_str(action.get('kind')):
        problems.append('mark needs a non-empty kind')
    if action.get('style') != 'highlight':
        problems.append(f'mark style must be "highlight", got {action.get("style")!r}')
    if 'span' in action and 'spans' in action:
        return problems + ['mark has both span and spans']
    spans = action['spans'] if 'spans' in action else action.get('span')
    if 'spans' not in action and isinstance(spans, str):  # legacy single span: a one-item list
        spans = [spans]
    if not isinstance(spans, list) or not spans:
        return problems + ['mark spans is empty']
    if len(spans) > MAX_SPANS:
        return problems + [f'mark lists more than {MAX_SPANS} spans']
    if not all(isinstance(s, str) and s for s in spans):
        return problems + ['mark spans must all be non-empty strings']
    padded = [s for s in spans if s != s.strip()]
    if padded:
        return problems + [f'mark span {s!r} has leading or trailing whitespace' for s in padded]
    placed = assign_occurrences(text, _prior_ranges(text, prior), spans)
    for span, rng in zip(spans, placed):
        if rng is None:
            if span not in text:
                problems.append(f'mark span {span!r} is not exact text in current_text (case and characters must match)')
            else:
                problems.append(f'mark span {span!r} is already marked, overlaps another entry, or is listed more '
                                'often than it has unmarked occurrences')
        elif not _on_word_boundary(span, text, rng[0]):
            problems.append(f'mark span {span!r} would land inside a longer word in current_text')
    return problems


def _on_word_boundary(span: str, text: str, start: int) -> bool:
    """True when the occurrence at `start` has no alphanumeric character directly before or after it."""
    end = start + len(span)
    before_ok = start == 0 or not text[start - 1].isalnum() or not span[0].isalnum()
    after_ok = end == len(text) or not text[end].isalnum() or not span[-1].isalnum()
    return before_ok and after_ok


def delegate_state(stream_text: str) -> tuple[list[str], list[str], str | None]:
    """(open delegates with a ready result, open delegates still pending, the latest user event's state).

    A delegate is open from its prior line (which carries its id) until a skip or respond names it."""
    events, prior = _parse(_before_current_text(stream_text))
    issued = [a.get('id') for a in prior if a.get('action') == 'delegate' and a.get('id')]
    closed = {a.get('source') for a in prior if a.get('action') in ('skip', 'respond')}
    arrived = {e['tool_id'] for e in events if e['source'] == 'tool'}
    open_ = [d for d in issued if d not in closed]
    users = [e for e in events if e['source'] == 'user']
    return ([d for d in open_ if d in arrived], [d for d in open_ if d not in arrived],
            users[-1]['state'] if users else None)


def is_hold(stream_text: str, action: dict) -> bool:
    """An idle that holds a ready result: an open delegate's result has arrived and the user is still typing."""
    ready, _, state = delegate_state(stream_text)
    return action.get('action') == 'idle' and bool(ready) and state == 'active'
