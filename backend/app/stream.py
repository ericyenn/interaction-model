"""Turns a live text box into the event stream the trained model reads."""

from __future__ import annotations

import bisect
import time
from dataclasses import asdict
from typing import Any, Callable

from .contract import PIN_FIRST_EVENTS, whole_words
from .model_schema import PREDICT_MARKER, Event, PriorAction, current_text, format_action, render_event
from .schema import assign_occurrences, mark_spans, normalize_mark, render_prior_mark, uses_v3_stream

TOO_LONG = 'Document is longer than the model prompt limit'


def _render_event(e: Event, version: str) -> str:
    """`render_event`, except that v3 tool events carry no `status` (v3 results never fail)."""
    if not uses_v3_stream(version) or e.source != 'tool':
        return render_event(e)
    attrs = (f'index={e.index} t+{e.t_ms}ms source={e.source} state={e.state} '
             f'revised={str(e.revised).lower()} tool_id={e.tool_id}')
    return f'<stream_event {attrs}>\n{e.text}\n</stream_event>'


def _render(events: list[Event], prior: list[PriorAction], version: str = 'v2') -> str:
    """`model_schema.render_stream`, except that prior actions are never dropped.

    With every event present the output is byte-equal to `render_stream`. When the window
    has dropped events, a prior action whose event is gone is printed after the nearest kept
    event below its index, keeping its original `after=N`. Dropped events form one gap
    (between the pinned and the recent events, or at the start once the pinned ones go too),
    so the lines land exactly where the gap is; with no kept event below, they come first.
    """
    kept = [e.index for e in events]  # ascending
    leading: list[PriorAction] = []
    by_index: dict[int, list[PriorAction]] = {}
    for p in prior:
        i = bisect.bisect_right(kept, p.after_index)
        if i:
            by_index.setdefault(kept[i - 1], []).append(p)
        else:
            leading.append(p)

    def lines_of(p: PriorAction) -> list[str]:
        if p.action.get('action') == 'mark':  # v1: one single-span line per span; v2: one line
            bodies = render_prior_mark(p.action, version)
        elif uses_v3_stream(version) and p.action.get('action') == 'respond':
            # an earlier reply shows only its source (the text is the user-facing reply, not stream context)
            bodies = [format_action({'action': 'respond', 'source': p.action.get('source')})]
        else:
            bodies = [format_action(p.action)]
        return [f"<assistant_action after={p.after_index}>{b}</assistant_action>" for b in bodies]

    lines = [x for p in leading for x in lines_of(p)]
    for e in events:
        lines.append(_render_event(e, version))
        lines.extend(x for p in by_index.get(e.index, []) for x in lines_of(p))
    lines.append(f"<current_text>\n{current_text(events)}\n</current_text>")
    lines.append(PREDICT_MARKER)
    return "\n".join(lines)


class StreamBuilder:
    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._events: list[Event] = []
        self._prior: list[PriorAction] = []
        self._text = ''
        self._chunk_start = 0  # offset in _text where the last user chunk begins
        self._restarts = 0
        self._paused = False
        self._last_t: float | None = None
        self._appended = 0  # monotonic count of events ever appended (survives restarts)
        self._sampled: str | None = None  # raw text of the previous snapshot
        self._changed_at: float | None = None  # time of the latest snapshot whose raw text changed

    @property
    def text(self) -> str:
        """The text the stream has observed so far (may lag the box while typing)."""
        return self._text

    @property
    def restarts(self) -> int:
        return self._restarts

    @property
    def prior_actions(self) -> list[dict[str, Any]]:
        """The recorded prior actions (a restart carries the surviving ones), oldest first."""
        return [p.action for p in self._prior]

    @property
    def last_time(self) -> float | None:
        """Clock time of the latest event (None before the first)."""
        return self._last_t

    def _add(self, at: float | None = None, **fields: Any) -> Event:
        t = self._now() if at is None else at
        if self._last_t is not None and t < self._last_t:
            t = self._last_t  # never before the latest event
        t_ms = 0 if self._last_t is None else round((t - self._last_t) * 1000)
        self._last_t = t
        event = Event(index=len(self._events), t_ms=t_ms, **fields)
        self._events.append(event)
        self._appended += 1
        return event

    def _restart(self, text: str, at: float | None = None) -> None:
        """Start over from the full text, keeping the assistant's history (see `_carry`)."""
        self._restarts += 1
        tools = [e for e in self._events if e.source == 'tool']
        prior = self._prior
        self._events = []
        self._prior = []
        self._text = ''
        self._chunk_start = 0
        self._last_t = None
        self._append(text, at)
        if self._events:  # a cleared (or blank) box is a fresh slate
            self._carry(text, tools, prior)

    def _carry(self, text: str, tools: list[Event], prior: list[PriorAction]) -> None:
        """Re-attach the tool events and prior actions of the stream that was just dropped.

        Tool events follow event 0 in their original order (gap 0). A prior action goes where it
        is causal: marks, delegates and responds after event 0; an integrate after the tool event it
        names (event 0 if that event is gone); a skip after the last carried tool event. Marks
        keep only the spans that still get an occurrence of the new text, by the app's rule.
        """
        new_index: dict[str | None, int] = {}
        for e in tools:
            self._events.append(Event(index=len(self._events), t_ms=0, source='tool', state=e.state,
                                      revised=e.revised, text=e.text, tool_id=e.tool_id, status=e.status))
            new_index[e.tool_id] = len(self._events) - 1
        last_tool = len(self._events) - 1 if tools else 0
        taken: list[tuple[int, int]] = []
        for p in prior:
            action = p.action
            kind = action.get('action')
            if kind == 'mark':
                action = normalize_mark(action)
                spans = mark_spans(action)
                placed = assign_occurrences(text, taken, spans)
                kept = [(sp, r) for sp, r in zip(spans, placed) if r is not None]
                if not kept:
                    continue
                taken.extend(r for _, r in kept)
                action = {**action, 'spans': [sp for sp, _ in kept]}
                after = 0
            elif kind == 'integrate' or (kind in ('skip', 'respond') and 'source' in action):
                after = new_index.get(action.get('source'), 0)  # v3 skip/respond name their delegate
            elif kind == 'skip':
                after = last_tool
            else:
                after = 0
            self._prior.append(PriorAction(after_index=after, action=action))

    def _append(self, text: str, at: float | None = None) -> None:
        suffix = text[len(self._text):]
        chunk = suffix.strip()
        if chunk:
            self._add(at, source='user', state='active', revised=False, text=chunk)
            self._chunk_start = len(text) - len(suffix.lstrip())
        self._text = text

    def observe(self, text: str, typing: bool, at: float | None = None, pause_at: float | None = None) -> None:
        """`at` timestamps any user chunk this adds and `pause_at` the `paused` event (default: now)."""
        old = self._text
        if text != old:
            self._paused = False
            if text.startswith(old) and (
                not old or old[-1].isspace() or text[len(old)].isspace()
            ):
                self._append(text, at)
            elif self._events and text.startswith(old[: self._chunk_start]) and text[self._chunk_start:].strip():
                chunk = text[self._chunk_start:].strip()
                if chunk != old[self._chunk_start:].strip():
                    self._add(at, source='user', state='active', revised=True, text=chunk)
                self._chunk_start = len(text) - len(text[self._chunk_start:].lstrip())
                self._text = text
            else:
                self._restart(text, at)
        if not typing and self._events and not self._paused:
            self._add(pause_at, source='user', state='paused', revised=False, text='')
            self._paused = True

    def observe_snapshot(self, text: str, typing: bool, at: float | None = None) -> bool:
        """Apply one sampled text-box snapshot; True if it appended at least one event.

        While typing, an unfinished last word is held back, and a held-back text that only
        shrinks the stream waits for the next extending sample or the pause. The pause sample
        stamps the words it brings in with the time of the last sample that changed the text,
        so the `paused` event (stamped `at`) carries the quiet time. `at` defaults to now; a
        replay passes the recorded sample time and the builder's own clock is never read.
        """
        now = self._now() if at is None else at
        before = self._appended
        if text != self._sampled:
            self._sampled = text
            self._changed_at = now
        if typing:
            held = whole_words(text)
            if self._text.startswith(held) and held != self._text:
                return False
            self.observe(held, True, now)
        else:
            changed = now if self._changed_at is None else self._changed_at
            self.observe(text, False, changed, pause_at=now)
        return self._appended > before

    def add_tool_result(self, tool_id: str, text: str, status: str = 'lookup_ready', at: float | None = None) -> None:
        self._add(at, source='tool', state='active', revised=False, text=text, tool_id=tool_id, status=status)

    def record_action(self, action: dict[str, Any]) -> bool:
        """Attach a non-idle action after the latest event; False if nothing was recorded."""
        if action.get('action') == 'idle' or not self._events:
            return False
        self._prior.append(PriorAction(after_index=self._events[-1].index, action=action))
        return True

    def resume(self, at: float) -> None:
        """Continue a restored stream: the next gap is measured from `at` (the restore), and
        no change time carries over from before it (it may come from another process)."""
        self._last_t = at if self._events else None
        self._changed_at = None

    def render(self, max_chars: int, pin_first: int = PIN_FIRST_EVENTS, version: str = 'v2') -> tuple[str, bool]:
        """Render within `max_chars`: keep the first `pin_first` and the newest events.

        Oldest unpinned events are dropped first; prior actions and `<current_text>` (the
        full document) are always kept. Pinned events are kept only while they fit. Raises ValueError(TOO_LONG) only when
        the current text alone cannot fit.
        """
        events = list(self._events)
        full = current_text(self._events)
        dropped = False
        while True:
            text = _render(events, self._prior, version)
            if dropped:
                # Dropping events must not shrink the document the model sees.
                partial = f'<current_text>\n{current_text(events)}\n</current_text>\n{PREDICT_MARKER}'
                text = text[: len(text) - len(partial)] + f'<current_text>\n{full}\n</current_text>\n{PREDICT_MARKER}'
            if len(text) <= max_chars:
                return text, dropped
            if not events:
                raise ValueError(TOO_LONG)
            # Oldest unpinned first; pinned events go too once nothing else is left.
            events.pop(pin_first if len(events) > pin_first else 0)
            dropped = True

    def to_json(self) -> dict[str, Any]:
        return {
            'events': [asdict(e) for e in self._events],
            'prior': [asdict(p) for p in self._prior],
            'text': self._text,
            'chunk_start': self._chunk_start,
            'restarts': self._restarts,
            'paused': self._paused,
            'sampled': self._sampled,
            'changed_at': self._changed_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any], now: Callable[[], float] = time.monotonic,
                  at: float | None = None) -> 'StreamBuilder':
        """Restore a saved stream and `resume` it at `at` (default: now)."""
        sb = cls(now=now)
        sb._events = [Event(**e) for e in data['events']]
        sb._prior = [PriorAction(**p) for p in data['prior']]
        for p in sb._prior:  # sessions saved before multi-span marks hold the single `span` form
            if p.action.get('action') == 'mark' and 'span' in p.action:
                p.action = normalize_mark(p.action)
        sb._text = data['text']
        sb._chunk_start = data['chunk_start']
        sb._restarts = data['restarts']
        sb._paused = data['paused']
        sb._sampled = data.get('sampled')  # older sessions lack it
        sb.resume(now() if at is None else at)
        return sb
