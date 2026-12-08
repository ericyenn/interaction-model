"""Decision points for synthetic sessions: the app's single pending slot with simulated latency.

Keystrokes are sampled with the browser's clock (`contract.sample_snapshots`) and fed to the
app's own `StreamBuilder`, so a point's `stream_text` is what the live app would have rendered.

Timing model (see docs/input-contract-v2.md, "Decisions"):
- A decision starts when the slot is free and the stream has moved since the last decision. Its
  prompt is rendered at that moment. Snapshots arriving while it runs only update the stream.
- It finishes `latency` seconds later. Only then is its action recorded (`record_action`), so a
  later prompt shows it only if it started after that finish. A `delegate` also schedules its
  tool result at `finish + delay_s`.
- When it finishes and the stream moved, exactly one new decision runs on the latest stream.
- A `mark` answer that names at least one span (`mark_spans`) also asks for a follow-up decision, as the
  live controller does for v2 prompts: when the stream did not move, it starts at the finish time
  with trigger `followup`, and the only difference from the previous prompt is the new prior-action
  line. At most `FOLLOWUP_CAP` in a row; a new stream move (snapshot event or restart) or a tool result
  resets the count, and a follow-up answered anything but a marking ends the chain.
- At one instant the order is: decision finish, tool result, snapshots; then a decision may start.

Simplifications against the live controller (labels are idealised, not replayed through it):
the follow-up count resets only on an appended event or a restart, while the app resets it on every changed
input, including a snapshot that appends no event, so in a rare interleaving the generator can emit fewer
follow-ups than the app, never more;
a labelled action is always recorded (live blocks a non-mark action as stale if the text moved
meanwhile, and records a mark at the editor's ack), and the live duplicate-query and
three-lookups-per-context limits are not applied.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..contract import FOLLOWUP_CAP, PIN_FIRST_EVENTS, PROMPT_CAP_TOKENS, Snapshot, sample_snapshots
from ..schema import PROMPT_VERSIONS, canonical_action, mark_spans, system_prompt
from ..stream import StreamBuilder
from ..trained_policy import RENDER_MAX_CHARS, shrunk_max_chars

Labeler = Callable[[str], dict]
Trigger = Literal['chunk', 'revision', 'pause', 'tool', 'restart', 'followup']

CHARS_PER_TOKEN = 4  # the default token counter: len(text) / 4, rounded up
# Tokens the chat prompt adds around the stream (system prompt, chat template, assistant prefill). A caller
# that passes a real tokenizer count still gets this subtracted from the cap, so it is a safe margin.
PROMPT_OVERHEAD_TOKENS_V2 = 450  # the v2 prompt (about 1,450 characters)


def prompt_overhead_tokens(version: str = 'v3') -> int:
    """Tokens the chat prompt adds around the stream: the version's system prompt (chars/4, rounded up) plus a
    100-token margin for the chat template and prefill; never below the old v2 figure."""
    return max(PROMPT_OVERHEAD_TOKENS_V2, estimate_tokens(system_prompt(version)) + 100)

LATENCY_SIGMA = 0.5  # sigma of the lognormal latency draw; mu is set so the mean is latency_mean_s
_PRIORITY = ('restart', 'tool', 'pause', 'revision', 'chunk')


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


PROMPT_OVERHEAD_TOKENS = prompt_overhead_tokens('v3')


@dataclass
class ToolScript:
    trigger_query_contains: str
    result_text: str
    status: str = 'lookup_ready'
    delay_s: float = 2.5
    arrive_after: str = ''  # v3: the result is held until the box contains this text (e.g. the user's own answer)


@dataclass
class PendingPoint:
    session_id: str
    index: int
    t: float
    trigger: Trigger
    event_id: int
    stream_text: str
    # No snapshot and no timed event (tool result) remains when the point is created. A delegate
    # answered at this point can still schedule a later tool point, so it may not be the true last
    # point; that later point is a tool point, which is always asked anyway.
    is_last: bool = False


@dataclass
class LabeledPoint:
    session_id: str
    index: int
    t: float
    trigger: Trigger
    event_id: int
    stream_text: str
    action: dict
    skipped_ahead: int


def _ms(t: float) -> float:
    """Round to the millisecond, as the controller's clock does."""
    return round(t * 1000) / 1000


class SessionRun:
    """One synthetic session, stepped: `next_point()` then `answer(action)`, until `next_point()` is None.

    `event_id` counts stream moves (a sample that added an event or cleared the box, or a tool
    result), from 1; `skipped_ahead` is how many moves a point jumped over since the last decision.
    `token_counter` counts the stream text (default: 4 characters per token); the prompt cap is
    `PROMPT_CAP_TOKENS` minus `PROMPT_OVERHEAD_TOKENS`, applied with the same oldest-first
    shrink loop as `TrainedTransport.fit`. `snapshots` replaces the sampled keystrokes (for replaying
    recorded traces).
    """

    def __init__(self, session_id: str, keystrokes: list[tuple[float, str]], rng: random.Random,
                 tools: list[ToolScript] | tuple[ToolScript, ...] = (),
                 latency_s: tuple[float, float] = (1.2, 6.0), latency_mean_s: float = 2.8,
                 token_counter: Callable[[str], int] | None = None,
                 snapshots: list[Snapshot] | None = None, version: str = 'v3') -> None:
        if version not in PROMPT_VERSIONS:
            raise ValueError(f'unknown prompt version {version!r}; expected one of {PROMPT_VERSIONS}')
        self.session_id = session_id
        self.version = version  # 'v1' only for replaying recorded v1 app prompts; the app asks no follow-ups there
        self._init = (keystrokes, tools, latency_s, latency_mean_s, token_counter, snapshots, version)
        self._rng_state = rng.getstate()  # for `dry_points`
        self.points: list[LabeledPoint] = []
        self.dropped: list[str] = []
        self._rng = rng
        self._tools = list(tools)
        self._latency = latency_s
        self._mean = latency_mean_s
        self._count = token_counter or estimate_tokens
        self._snaps = list(sample_snapshots(keystrokes) if snapshots is None else snapshots)
        self._next_snap = 0
        self._sb = StreamBuilder(now=lambda: (_ for _ in ()).throw(AssertionError('clock read')))
        self._timed: list[tuple[float, int, int, Any]] = []  # (time, kind rank, seq, payload)
        self._seq = 0
        self._now = 0.0
        self._moves = 0
        self._decided_moves = 0  # moves at the start of the last decision attempt
        self._kinds: list[str] = []  # trigger kinds of the moves since the last decision attempt
        self._busy_until: float | None = None
        self._finish: tuple[dict, float] | None = None  # (action, finish time) once answered
        self._pending: tuple[PendingPoint, float, int] | None = None  # (point, latency, skipped_ahead)
        self._tool_n = 0
        self._open: set[str] = set()  # v3: delegates not yet skipped or responded
        self._ready: dict[str, str] = {}  # v3: delegates whose result arrived -> result text
        self._used_scripts: set[int] = set()  # v3: indices of scripts already scheduled
        self._followups_left = FOLLOWUP_CAP  # follow-ups still allowed in a row
        self._followup_due = False  # a mark was just recorded and the stream has not moved since

    # --- public stepping API -------------------------------------------------------

    def next_point(self) -> PendingPoint | None:
        if self._pending is not None:
            raise RuntimeError('next_point called again before answer')
        while True:
            if self._busy_until is None and (self._moves > self._decided_moves or self._followup_due):
                point = self._start_decision()
                if point is not None:
                    return point
                continue
            t = self._next_time()
            if t is None:
                return None
            self._now = t
            self._process(t)

    def answer(self, action: dict) -> None:
        if self._pending is None:
            raise RuntimeError('answer called with no pending point')
        point, latency, skipped = self._pending
        self._pending = None
        self.points.append(LabeledPoint(point.session_id, point.index, point.t, point.trigger,
                                        point.event_id, point.stream_text, action, skipped))
        finish = _ms(point.t + latency)
        self._busy_until = finish
        self._push(finish, 0, ('finish', action))

    def dry_points(self) -> list[PendingPoint]:
        """The points of an all-idle run of a fresh copy of this session (same inputs, same rng
        draws), for planning how many points will be asked. Does not touch this run."""
        keystrokes, tools, latency_s, mean, counter, snaps, version = self._init
        rng = random.Random()
        rng.setstate(self._rng_state)
        fresh = SessionRun(self.session_id, keystrokes, rng, tools, latency_s, mean, counter, snaps, version)
        out = []
        while (point := fresh.next_point()) is not None:
            out.append(point)
            fresh.answer({'action': 'idle'})
        return out

    # --- internals -----------------------------------------------------------------

    def _push(self, t: float, rank: int, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self._timed, (t, rank, self._seq, payload))

    def _next_time(self) -> float | None:
        times = [self._timed[0][0]] if self._timed else []
        if self._next_snap < len(self._snaps):
            times.append(_ms(self._snaps[self._next_snap].at))
        return min(times) if times else None

    def _process(self, t: float) -> None:
        """Apply everything due at `t`: finish, then tool results, then snapshots."""
        while self._timed and self._timed[0][0] <= t:
            _, _, _, payload = heapq.heappop(self._timed)
            if payload[0] == 'finish':
                self._on_finish(payload[1], t)
            else:
                _, tool_id, script = payload
                if script.arrive_after and self._next_snap < len(self._snaps) \
                        and ' '.join(script.arrive_after.lower().split()) not in ' '.join(self._sb.text.lower().split()):
                    self._push(_ms(t + 0.25), 1, payload)  # not yet: wait for the text (delivered anyway at the end)
                    continue
                self._sb.add_tool_result(tool_id, script.result_text, script.status, at=t)
                if script.status == 'lookup_ready':
                    self._ready[tool_id] = script.result_text
                self._moved('tool')  # a tool result also resets the follow-up chain
        while self._next_snap < len(self._snaps) and _ms(self._snaps[self._next_snap].at) <= t:
            snap = self._snaps[self._next_snap]
            self._next_snap += 1
            self._on_snapshot(snap, _ms(snap.at))

    def _on_finish(self, action: dict, t: float) -> None:
        self._busy_until = None
        try:  # recorded as the app records it: canonical keys, v2 mark form
            action = canonical_action(action, self.version if self.version in ('v3', 'v4') else 'v2')
        except ValueError:
            return  # not an action: nothing is recorded, as for a failed live decision
        if mark_spans(action):
            self._sb.record_action(action)
            if self.version in ('v2', 'v3', 'v4') and self._followups_left > 0:
                self._followups_left -= 1
                self._followup_due = True
            return
        if self.version in ('v3', 'v4'):
            self._finish_v3(action, t)
            return
        self._sb.record_action(action)
        if action.get('action') != 'delegate':
            return
        n, self._tool_n = self._tool_n, self._tool_n + 1
        query = str((action.get('args') or {}).get('query', '')).lower()
        script = next((s for s in self._tools if s.trigger_query_contains.lower() in query), None)
        if script is not None:
            self._push(_ms(t + script.delay_s), 1, ('tool', f'lookup_{n}', script))

    def _finish_v3(self, action: dict, t: float) -> None:
        """v3: a delegate gets the next id (shown on its prior line) and its script is matched on `task`;
        a skip of a still-pending delegate cancels that delegate's scheduled result."""
        kind = action.get('action')
        if kind == 'delegate':
            tid = f'lookup_{self._tool_n}'
            self._tool_n += 1
            self._sb.record_action({**action, 'id': tid})
            self._open.add(tid)
            task = str(action.get('task', '')).lower()
            free = [i for i in range(len(self._tools)) if i not in self._used_scripts]
            hit = [i for i in free if self._tools[i].trigger_query_contains.lower() in task]
            pick = hit[0] if hit else (free[0] if len(free) == 1 else None)  # a paraphrased task still gets the only one left
            if pick is not None:
                self._used_scripts.add(pick)
                self._push(_ms(t + self._tools[pick].delay_s), 1, ('tool', tid, self._tools[pick]))
            return
        if kind == 'skip':
            src = action.get('source')
            kept = [x for x in self._timed if not (x[3][0] == 'tool' and x[3][1] == src)]
            if len(kept) != len(self._timed):
                self._timed = kept
                heapq.heapify(self._timed)
        self._sb.record_action(action)
        if kind in ('skip', 'respond'):
            self._open.discard(action.get('source'))
        if kind == 'respond':
            # As in the app: every other open delegate with a ready result is said in the same breath (its
            # result text as the reply), so the stream shows each of them as answered.
            for other in sorted(self._open & set(self._ready), key=lambda x: int(x.split('_')[1])):
                self._sb.record_action({'action': 'respond', 'source': other, 'text': self._ready[other]})
                self._open.discard(other)
        if kind in ('skip', 'respond'):
            if self._open and self._followups_left > 0:  # another delegate is still open: decide again
                self._followups_left -= 1
                self._followup_due = True

    def _on_snapshot(self, snap: Snapshot, at: float) -> None:
        before = self._sb.restarts
        appended = self._sb.observe_snapshot(snap.text, snap.typing, at=at)
        restarted = self._sb.restarts > before
        if appended or (restarted and not self._sb.text.strip()):
            self._moved('restart' if restarted else self._last_event_kind())

    def _last_event_kind(self) -> str:
        last = self._sb._events[-1]  # StreamBuilder keeps no public view of its events
        if last.state == 'paused':
            return 'pause'
        return 'revision' if last.revised else 'chunk'

    def _moved(self, kind: str) -> None:
        self._moves += 1
        self._kinds.append(kind)
        self._followups_left = FOLLOWUP_CAP
        self._followup_due = False

    def _draw_latency(self) -> float:
        lo, hi = self._latency
        mu = math.log(self._mean) - LATENCY_SIGMA ** 2 / 2
        return _ms(min(max(self._rng.lognormvariate(mu, LATENCY_SIGMA), lo), hi))

    def _fit(self) -> str | None:
        """The rendered stream within the token cap, or None when the current text alone cannot fit."""
        budget = PROMPT_CAP_TOKENS - (prompt_overhead_tokens(self.version) if self.version in ('v3', 'v4')
                                      else PROMPT_OVERHEAD_TOKENS_V2)
        max_chars = RENDER_MAX_CHARS
        while True:
            try:
                text, _ = self._sb.render(max_chars, PIN_FIRST_EVENTS, version=self.version)
            except ValueError:
                return None
            tokens = self._count(text)
            if tokens + 1 <= budget:
                return text
            max_chars = shrunk_max_chars(len(text), tokens, budget)

    def _start_decision(self) -> PendingPoint | None:
        """Start a decision at `self._now`; None when it makes no point (and takes no time)."""
        kinds, self._kinds = self._kinds, []
        followup = self._followup_due and self._moves == self._decided_moves
        self._followup_due = False  # a moved stream is decided by the regular decision instead
        moves, skipped = self._moves, 0 if followup else self._moves - self._decided_moves - 1
        self._decided_moves = moves
        if not self._sb.text.strip():
            return None  # empty box or no whole word yet: the app makes no model call
        text = self._fit()
        if text is None:
            self.dropped.append('too-long')
            return None
        trigger = 'followup' if followup else next(k for k in _PRIORITY if k in kinds)
        is_last = self._next_snap >= len(self._snaps) and not self._timed
        point = PendingPoint(self.session_id, len(self.points), self._now, trigger, moves, text, is_last)
        self._pending = (point, self._draw_latency(), skipped)
        return point


def run_session(session_id: str, keystrokes: list[tuple[float, str]], labeler: Labeler,
                rng: random.Random, tools: list[ToolScript] | tuple[ToolScript, ...] = (),
                latency_s: tuple[float, float] = (1.2, 6.0), latency_mean_s: float = 2.8,
                token_counter: Callable[[str], int] | None = None) -> tuple[list[LabeledPoint], list[str]]:
    run = SessionRun(session_id, keystrokes, rng, tools, latency_s, latency_mean_s, token_counter)
    while (point := run.next_point()) is not None:
        run.answer(labeler(point.stream_text))
    return run.points, run.dropped
