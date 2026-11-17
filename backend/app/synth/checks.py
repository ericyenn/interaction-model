"""Deterministic checks on a labeled decision point (stream text + proposed action).

Pure functions; no I/O. The stream is parsed from its rendered text (the format in
`app.model_schema`): `<stream_event>` blocks, `<assistant_action>` lines and the final
`<current_text>` block.
"""

from __future__ import annotations

import json
import re

from ..schema import (ACTIONS, CANONICAL_FIELDS, MAX_SPANS, PREDICT_MARKER, REQUIRED_KEYS, assign_occurrences,
                      mark_spans)

MIN_QUERY_WORDS = 3  # a lookup query must stand on its own (a later small-model backend reads it as a question)

_ITEM = re.compile(
    r'<stream_event index=(?P<index>\d+) t\+\d+ms source=(?P<source>\w+) state=(?P<state>\w+) '
    r'revised=\w+(?: tool_id=(?P<tool_id>\S+) status=\S+)?>\n.*?\n</stream_event>'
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


def check_point(stream_text: str, action: dict) -> list[str]:
    """Problems with `action` as the label for `stream_text`; an empty list means it is valid."""
    if not isinstance(action, dict):
        return ['action is not an object']
    kind = action.get('action')
    if kind not in ACTIONS:
        return [f'unknown action {kind!r}']
    missing = [k for k in REQUIRED_KEYS[kind] if k not in action]
    if missing:
        return [f'{kind} is missing keys: {", ".join(missing)}']
    events, prior = _parse(_before_current_text(stream_text))
    text = current_text_of(stream_text)
    problems: list[str] = []
    allowed = set(CANONICAL_FIELDS[kind]) | ({'span'} if kind == 'mark' else set())  # legacy single span
    extras = sorted(set(action) - allowed)
    if extras:
        problems.append(f'{kind} has extra keys: {", ".join(extras)} (remove them)')
    if kind == 'mark':
        problems += _check_mark(action, text, prior)
    elif kind == 'delegate':
        if action.get('tool') != 'lookup':
            problems.append('delegate tool must be "lookup"')
        args = action.get('args')
        if not isinstance(args, dict) or not _nonempty_str(args.get('query')):
            problems.append('delegate needs a non-empty args.query')
        elif len(args['query'].split()) < MIN_QUERY_WORDS:
            problems.append(f'delegate args.query needs at least {MIN_QUERY_WORDS} words: a self-contained query, not a keyword')
        pending = (sum(1 for a in prior if a.get('action') == 'delegate')
                   - sum(1 for e in events if e['source'] == 'tool'))
        if pending > 0:
            problems.append('a delegate is already pending (no tool result since it)')
    elif kind in ('integrate', 'skip'):
        ids = {e['tool_id'] for e in events if e['source'] == 'tool' and e['tool_id']}
        handled = [a for a in prior if a.get('action') in ('integrate', 'skip')]
        if kind == 'integrate' and action.get('source') in {a.get('source') for a in handled}:
            problems.append(f'tool result {action.get("source")!r} was already integrated or skipped')
        elif ids and len(handled) >= sum(1 for e in events if e['source'] == 'tool'):
            problems.append('every tool result in the stream is already integrated or skipped')
        if kind == 'integrate':
            if not _nonempty_str(action.get('text')):
                problems.append('integrate needs non-empty text')
            if action.get('source') not in ids:
                problems.append(f'integrate source {action.get("source")!r} is not a tool id in the stream')
        else:
            if not _nonempty_str(action.get('reason')):
                problems.append('skip needs a non-empty reason')
            if not ids:
                problems.append('skip with no tool result in the stream')
    elif kind == 'respond':
        if not _nonempty_str(action.get('text')):
            problems.append('respond needs non-empty text')
        users = [e for e in events if e['source'] == 'user']
        if users and users[-1]['state'] == 'active':
            problems.append('respond while the latest user event is state=active')
    return problems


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
