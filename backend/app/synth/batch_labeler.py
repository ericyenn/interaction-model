"""File-based labeling rounds (the default labeler: Claude subagents work through files).

Protocol, three lines per round (the controller does these by hand or via `drive`):
  1. `export_round(runs, work_dir/'round_001.jsonl', state=state)` writes `{point_id, stream_text}` rows
     (plus `problem` on a retry) and `rules.md` (system prompt + teacher rules) next to it.
  2. A blind labeler subagent reads `rules.md` and the rows and writes `{point_id, action}` jsonl.
  3. `import_round(runs, labels.jsonl, state=state)` checks and applies the answers; repeat until
     `export_round` returns 0. `drive(runs, work_dir, labeler_hook)` runs this loop.

The labeler is blind: rows carry an opaque `point_id` and the rendered stream only. The map
`point_id -> (session_id, index)` lives in `RoundState` (memory, and `<work_dir>/state.json`, a record
only). Point ids are derived from the seed, so they are the same in every run of the same inputs.

Resume: `drive` appends every accepted answer (and every drop) to `<work_dir>/answers.jsonl` as
`{session_id, index, stream_sha, action}` (+ `dropped`) when it happens. `drive(..., resume=True)` loads
that log and answers a selected point from it locally (no round) when its `(session_id, index)` has an
entry and the sha256 of its stream matches; a mismatch (nondeterminism, or changed rules or contract)
raises ValueError naming the session and index. New rounds continue after the highest existing round
file, so a round written but never answered is never read again. Without `resume`, a work dir that
already holds round files or an answers log is refused.

Failures: an invalid or check-failing label is re-exported next round with a `problem` field (the
check message, the only extra field). After `MAX_ATTEMPTS` failed attempts the point is dropped: the
session is answered `{"action": "idle"}` only so the stream can continue, `'label-failed'` is added to
`run.dropped`, and the point is recorded in `RoundState.dropped_points` as
`{session_id, index, reason}`. That idle is NOT a training label: `build.py` must exclude every
`(session_id, index)` in `dropped_points` (also persisted under `dropped_points` in `state.json`
and returned by `drive`). Points not selected for asking are answered idle too, listed under `unselected`
(also in `state.json` and returned by `drive`); `build.py` skips them (they are not written at all). A point the labeler leaves unanswered counts as an invalid attempt.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..schema import ACTIONS_V3, ACTIONS_V4, REQUIRED_KEYS_V3, REQUIRED_KEYS_V4, canonical_action, system_prompt
from .checks import at_boundary, check_point, current_text_of, delegate_state
from .labeler import TEACHER_RULES, rules_for
from .points import PendingPoint, SessionRun

MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class AskRates:
    """Which decision points are asked of the labeler. The simulation still runs every point
    (stream state, rng and prior actions stay exact); an unselected point is answered idle and is
    not a training example. `cap` limits asked non-tool points per session; tool points always ask,
    and so do follow-up points (`followup`, exempt from the cap and not counted in `expected_asked`)."""
    first_n: int = 2
    tool: float = 1.0
    restart: float = 0.3
    followup: float = 1.0
    pause: float = 0.6
    revision: float = 0.2
    chunk: float = 0.08
    cap: int = 24
    all: bool = False

    @classmethod
    def everything(cls) -> 'AskRates':
        return cls(all=True)


def expected_asked(points: list[PendingPoint], rates: AskRates, scale: float = 1.0) -> float:
    """Expected asked count for a session's points: first_n, last and tool points count 1; restart its
    rate; pause/revision/chunk their rate times `scale`. Follow-up points are exempt and not counted."""
    total = 0.0
    for p in points:
        if p.trigger == 'followup':
            continue
        if p.index < rates.first_n or p.is_last or p.trigger == 'tool':
            total += 1
        elif p.trigger == 'restart':
            total += rates.restart
        else:
            total += getattr(rates, p.trigger) * scale
    return total


def rate_scale(points: list[PendingPoint], rates: AskRates) -> float:
    """Factor on the pause/revision/chunk rates so a long document's expected asks fit the cap and
    spread over the whole document instead of filling the cap early. Deterministic: `points` come
    from an all-idle dry run of the session."""
    if rates.all:
        return 1.0
    fixed = expected_asked(points, rates, 0.0)
    variable = expected_asked(points, rates, 1.0) - fixed
    if variable <= 0:
        return 1.0
    return max(0.0, min(1.0, (rates.cap - fixed) / variable))


def _unit(point: PendingPoint, seed: int) -> float:
    digest = hashlib.sha256(f'{seed}|{point.session_id}|{point.index}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2 ** 64


def select_point(point: PendingPoint, asked_so_far: int, seed: int, rates: AskRates,
                 scale: float = 1.0) -> bool:
    """Pure and deterministic: depends on (seed, session, index), the trigger, `scale` (per session,
    from `rate_scale`) and this session's own asked count only. `asked_so_far` counts this session's
    earlier asked non-tool points. Tool points and the session's last point (`is_last`) are always
    asked and exempt from the cap; so are follow-up points (at rate `followup`, 1.0 by default)."""
    if rates.all or point.trigger == 'tool' or point.is_last:
        return True
    if point.trigger == 'followup':
        return rates.followup >= 1.0 or _unit(point, seed) < rates.followup
    if asked_so_far >= rates.cap:
        return False
    if point.index < rates.first_n:
        return True
    u = _unit(point, seed)
    rate = getattr(rates, point.trigger)
    return u < (rate if point.trigger == 'restart' else rate * scale)


WINDOW_MAX_ASKS = 12  # safety bound on asked non-tool points per session in window mode
DELEGATE_ASKS = 3  # asked moments per delegate (the first typing point with its result ready, and pauses)
_QUESTION = re.compile(r'[^.!?\n]*\?')
_ISSUED = re.compile(r'<assistant_action after=\d+>\{"action": "delegate"')


def _norm(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().lower()


@dataclass
class WindowCtx:
    """Per-session state of window selection: the cues still to see and what was asked per delegate.

    `cues` are the strings whose first full appearance is a decision moment: the request (instruction), a deleted
    request, a second request, a contradicting claim, and every question sentence of the final text."""
    cues: list[str]
    not_for_me: bool = False
    max_asks: int = WINDOW_MAX_ASKS
    asked: int = 0
    seen: set = field(default_factory=set)
    pause_due: bool = False
    by_delegate: dict = field(default_factory=dict)  # id -> {'n': asks, 'typing': bool, 'pause_text': str}

    @classmethod
    def for_scenario(cls, text: str, instruction: str | None, noise: dict, not_for_me: bool) -> 'WindowCtx':
        noise = noise or {}
        cues = [instruction or ''] + [str(noise.get(k) or '') for k in ('deleted_request', 'second_request',
                                                                        'contradiction')]
        cues += [q for q in _QUESTION.findall(text) if len(q.split()) >= 3]
        return cls(cues=list(dict.fromkeys(c for c in (_norm(x) for x in cues) if c)), not_for_me=not_for_me)


@dataclass
class BoundaryCtx:
    """v4 selection state: every boundary or pause is asked (up to `max_asks`); other points are idle by rule."""
    max_asks: int = 14
    asked: int = 0


def select_boundary(point: PendingPoint, ctx: BoundaryCtx) -> bool:
    """Ask a point whose latest user chunk ends a clause, sentence or line, or that is a pause."""
    if point.trigger == 'tool':
        return True
    if ctx.asked >= ctx.max_asks or not at_boundary(point.stream_text):
        return False
    ctx.asked += 1
    return True


def select_window(point: PendingPoint, ctx: WindowCtx) -> bool:
    """Window selection (mutates `ctx`). Asked:
    1. every tool point;
    2. the first point whose current text holds a cue in full (once per cue);
    3. a follow-up point while a delegate is open (after a skip or respond, or a mark);
    4. per open delegate, at most DELEGATE_ASKS: the first point with its result ready while the user is typing
       (state=active), and every pause (state=paused) whose text differs from the last pause asked for it;
    5. the first pause after a cue: in not-for-me sessions always, otherwise while no delegate has been issued
       yet (the cue point may have been labelled idle, e.g. a request without its final punctuation).
    Moments come from the latest user event's state, not the trigger. At most `ctx.max_asks` non-tool points."""
    if point.trigger == 'tool':
        return True
    if ctx.asked >= ctx.max_asks:
        return False
    text = _norm(current_text_of(point.stream_text))
    ready, pending, state = delegate_state(point.stream_text)
    want = False
    new = [c for c in ctx.cues if c not in ctx.seen and c in text]
    if new:
        ctx.seen.update(new)
        ctx.pause_due = True
        want = True
    elif point.trigger == 'followup' and (ready or pending):
        want = True
    elif ctx.pause_due and state == 'paused' and (ctx.not_for_me or not _ISSUED.search(point.stream_text)):
        ctx.pause_due = False
        want = True
    else:
        for d in ready + pending:
            b = ctx.by_delegate.setdefault(d, {'n': 0, 'typing': False, 'pause_text': None})
            if b['n'] >= DELEGATE_ASKS:
                continue
            if state == 'active' and d in ready and not b['typing']:
                b['typing'] = True
            elif state == 'paused' and b['pause_text'] != text:
                b['pause_text'] = text
            else:
                continue
            b['n'] += 1
            want = True
            break
    if want:
        ctx.asked += 1
    return want


@dataclass
class Pending:
    point_id: str
    index: int
    stream_text: str
    attempts: int = 0
    problem: str | None = None
    exported: bool = False


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class RoundState:
    salt: str | None = None  # None: derived from `seed`, so point ids are the same in every run
    pending: dict[str, Pending] = field(default_factory=dict)  # session_id -> point awaiting a label
    finished: set[str] = field(default_factory=set)
    dropped_points: list[dict] = field(default_factory=list)
    seed: int = 0
    rates: AskRates = field(default_factory=AskRates.everything)  # a bare RoundState asks every point
    unselected: list[dict] = field(default_factory=list)  # {session_id, index, trigger}: answered idle, not asked
    asked: dict[str, int] = field(default_factory=dict)  # session_id -> asked non-tool points
    scales: dict[str, float] = field(default_factory=dict)  # session_id -> rate_scale (dry run, cached)
    answers_path: Path | None = None  # every accepted answer (and drop) is appended here
    stored: dict[tuple[str, int], dict] = field(default_factory=dict)  # resume: logged answers not yet replayed
    replayed: int = 0
    windows: dict[str, WindowCtx] | None = None  # window mode: session id -> its selection state
    version: str = 'v3'  # prompt version of the labels (v4: backchannel allowed)
    rules: str = ''  # '' = the version's rules; 'dpo' = the DPO round's timing rules (reactions may land mid-sentence)

    def __post_init__(self) -> None:
        if self.salt is None:
            self.salt = _sha(f'point-id-salt:{self.seed}')[:16]

    def log_answer(self, sid: str, index: int, stream_text: str, action: dict, dropped: str | None = None) -> None:
        if self.answers_path is None:
            return
        entry = {'session_id': sid, 'index': index, 'stream_sha': _sha(stream_text), 'action': action}
        if dropped:
            entry['dropped'] = dropped
        with open(self.answers_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            f.flush()

    def point_id(self, session_id: str, index: int) -> str:
        return hashlib.sha256(f'{session_id}|{index}|{self.salt}'.encode()).hexdigest()[:16]

    def by_point_id(self) -> dict[str, str]:
        return {p.point_id: sid for sid, p in self.pending.items()}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'salt': self.salt, 'finished': sorted(self.finished), 'dropped_points': self.dropped_points,
                'unselected': self.unselected,
                'pending': {sid: vars(p) for sid, p in self.pending.items()}}
        path.write_text(json.dumps(data, indent=1))


def write_rules(path: Path, version: str = 'v3') -> None:
    path.write_text(system_prompt(version) + '\n' + rules_for(version))


def export_round(runs: dict[str, SessionRun], out_path: Path, max_items: int = 40,
                 state: RoundState | None = None) -> int:
    """Write up to `max_items` rows (one pending point per unfinished session); returns the count.

    A session whose point is still unanswered is re-exported, not advanced. Pass the same `state`
    to every call of a run; a fresh state adopts points already pending inside the runs.
    """
    state = state if state is not None else RoundState()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for sid in sorted(runs):
        if len(rows) >= max_items:
            break
        run = runs[sid]
        if sid in state.finished:
            continue
        pend = state.pending.get(sid)
        if pend is None:
            pend = _next_selected(run, sid, state)
            if pend is None:
                state.finished.add(sid)
                continue
        pend.exported = True
        row = {'point_id': pend.point_id, 'stream_text': pend.stream_text}
        if pend.problem:
            row['problem'] = pend.problem
        rows.append(row)
    rows.sort(key=lambda r: r['point_id'])  # hash order: row order leaks nothing about sessions
    out_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    write_rules(out_path.parent / 'rules.md', state.version)
    return len(rows)


def _next_selected(run: SessionRun, sid: str, state: RoundState) -> Pending | None:
    """Advance `run` to its next selected point (answering unselected ones idle); None when it ends."""
    while True:
        adopted = getattr(run, '_pending', None)  # a fresh state adopts a point already pending in the run
        point = adopted[0] if adopted is not None else run.next_point()
        if point is None:
            return None
        if state.windows is not None:
            ctx = state.windows[sid]
            chosen = select_boundary(point, ctx) if isinstance(ctx, BoundaryCtx) else select_window(point, ctx)
        else:
            if sid not in state.scales:
                state.scales[sid] = 1.0 if state.rates.all else rate_scale(run.dry_points(), state.rates)
            chosen = select_point(point, state.asked.get(sid, 0), state.seed, state.rates, state.scales[sid])
        if chosen:
            if point.trigger not in ('tool', 'followup'):
                state.asked[sid] = state.asked.get(sid, 0) + 1
            if _replay(run, sid, point, state):
                continue
            pend = state.pending[sid] = Pending(state.point_id(sid, point.index), point.index, point.stream_text)
            return pend
        run.answer({'action': 'idle'})  # stream continuity only; idle adds no prior-action line
        state.unselected.append({'session_id': sid, 'index': point.index, 'trigger': point.trigger})


def _replay(run: SessionRun, sid: str, point, state: RoundState) -> bool:
    """Answer `point` from the resume log when it has an entry; False when it must be asked."""
    entry = state.stored.pop((sid, point.index), None)
    if entry is None:
        return False
    if entry.get('stream_sha') != _sha(point.stream_text):
        raise ValueError(f'resume: the logged answer for session {sid!r} index {point.index} was given for a '
                         'different stream (nondeterminism, or changed rules or contract); start a new run '
                         '(--overwrite or a new directory)')
    run.answer(entry['action'])
    if entry.get('dropped'):
        run.dropped.append('label-failed')
        state.dropped_points.append({'session_id': sid, 'index': point.index, 'reason': entry['dropped']})
    state.replayed += 1
    return True


def _well_formed(action: object, version: str = 'v3') -> bool:
    names, required = (ACTIONS_V4, REQUIRED_KEYS_V4) if version == 'v4' else (ACTIONS_V3, REQUIRED_KEYS_V3)
    return isinstance(action, dict) and action.get('action') in names and all(k in action for k in required[action['action']])


def import_round(runs: dict[str, SessionRun], labels_path: Path, state: RoundState | None = None) -> dict:
    """Apply `{point_id, action}` lines. Returns counts: accepted, invalid, failed_checks, unknown, dropped."""
    state = state if state is not None else RoundState()
    res = {'accepted': 0, 'invalid': 0, 'failed_checks': 0, 'unknown': 0, 'dropped': 0}
    ids = state.by_point_id()
    seen: set[str] = set()
    for line in Path(labels_path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            pid = row['point_id']
        except (json.JSONDecodeError, KeyError, TypeError):
            res['invalid'] += 1
            continue
        sid = ids.get(pid) if isinstance(pid, str) else None
        if sid is None or pid in seen:
            res['unknown'] += 1
            continue
        seen.add(pid)
        pend, action = state.pending[sid], row.get('action')
        if not _well_formed(action, state.version):
            res['invalid'] += 1
            _fail(runs[sid], state, sid, pend, 'action is not a well-formed JSON action', res)
            continue
        problems = check_point(pend.stream_text, action, state.version, rules=state.rules)
        if problems:
            res['failed_checks'] += 1
            _fail(runs[sid], state, sid, pend, '; '.join(problems), res)
            continue
        label = canonical_action(action, state.version)  # the stored label is canonical (checks passed)
        runs[sid].answer(label)
        state.log_answer(sid, pend.index, pend.stream_text, label)
        del state.pending[sid]
        res['accepted'] += 1
    for sid, pend in list(state.pending.items()):  # exported but left unanswered
        if pend.exported and pend.point_id not in seen:
            res['invalid'] += 1
            _fail(runs[sid], state, sid, pend, 'no label was returned for this point', res)
    for pend in state.pending.values():
        pend.exported = False
    return res


def _fail(run: SessionRun, state: RoundState, sid: str, pend: Pending, problem: str, res: dict) -> None:
    pend.attempts += 1
    pend.problem = problem
    if pend.attempts < MAX_ATTEMPTS:
        return
    run.answer({'action': 'idle'})  # stream continuity only; the point is excluded from training
    run.dropped.append('label-failed')
    state.dropped_points.append({'session_id': sid, 'index': pend.index, 'reason': 'failed-checks'})
    state.log_answer(sid, pend.index, pend.stream_text, {'action': 'idle'}, dropped='failed-checks')
    del state.pending[sid]
    res['dropped'] += 1


ANSWERS = 'answers.jsonl'
_ROUND = re.compile(r'round_(\d+)\.jsonl$')


def drive(runs: dict[str, SessionRun], work_dir: Path, labeler_hook: Callable[[Path], Path | None],
          max_items: int = 40, max_rounds: int = 10_000, ask_rates: AskRates | None = None,
          seed: int = 0, resume: bool = False, windows: dict[str, WindowCtx] | None = None,
          version: str = 'v3', rules: str = '') -> dict:
    """Run rounds until every session is finished. `labeler_hook(round_file) -> labels_file`.

    `ask_rates=None` asks every point; otherwise `select_point` picks the asked subset and the rest
    are answered idle (listed under `unselected`, never training examples). `resume` replays the
    answers logged in `<work_dir>/answers.jsonl` first (see the module docstring); `replayed` counts them
    and `unused_answers` counts logged answers no point asked for."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log = work_dir / ANSWERS
    done = [int(m.group(1)) for f in work_dir.glob('round_*.jsonl') if (m := _ROUND.match(f.name))]
    stored: dict[tuple[str, int], dict] = {}
    if resume:
        for line in (log.read_text(encoding='utf-8').splitlines() if log.exists() else []):
            if line.strip():
                e = json.loads(line)
                stored[(e['session_id'], e['index'])] = e
    elif done or log.exists():
        raise FileExistsError(f'{work_dir} holds round files or {ANSWERS} from an earlier run; pass resume=True '
                              '(--resume) to continue it, or use a new work dir')
    state = RoundState(seed=seed, rates=ask_rates if ask_rates is not None else AskRates.everything(),
                       answers_path=log, stored=stored, windows=windows, version=version, rules=rules)
    log.touch()
    first = max(done, default=0)
    if resume and first and not (work_dir / f'round_{first:03d}.imported').exists():
        first -= 1  # the last round was written but never imported: export it again (same rows) and import it
    total = {'rounds': 0, 'accepted': 0, 'invalid': 0, 'failed_checks': 0, 'unknown': 0, 'dropped': 0}
    while total['rounds'] < max_rounds:
        round_file = work_dir / f'round_{first + total["rounds"] + 1:03d}.jsonl'
        if export_round(runs, round_file, max_items, state) == 0:
            break
        total['rounds'] += 1
        labels = labeler_hook(round_file)
        if labels is None:  # step mode: this round is not labelled yet; a later resume imports it
            state.save(work_dir / 'state.json')
            return {**total, 'pending_round': str(round_file), 'dropped_points': list(state.dropped_points),
                    'unselected': list(state.unselected), 'unfinished': sorted(s for s in runs if s not in state.finished),
                    'replayed': state.replayed, 'unused_answers': len(state.stored)}
        res = import_round(runs, Path(labels), state)
        (work_dir / f'round_{first + total["rounds"]:03d}.imported').touch()
        for k, v in res.items():
            total[k] += v
        state.save(work_dir / 'state.json')
    state.save(work_dir / 'state.json')
    unfinished = sorted(sid for sid in runs if sid not in state.finished)
    if state.stored:
        print(f'WARNING: {len(state.stored)} logged answers were not used (no selected point asked for them)')
    return {**total, 'dropped_points': list(state.dropped_points), 'unselected': list(state.unselected),
            'unfinished': unfinished, 'replayed': state.replayed, 'unused_answers': len(state.stored)}
