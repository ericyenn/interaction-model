"""Real-trace eval: replay `/trace` exports through SessionRun, label, write `eval.jsonl`.

Replay: each trace's snapshots (`t_ms`, `text`, `typing`) become the run's snapshots as recorded
(no re-sampling). Decision latency uses the default lognormal model of `SessionRun`, seeded per
session from the session id, not the recorded decision gaps: the recorded points reflect the app's
model of the day, and teacher-forced eval points are independent anyway.

Labeling: `labeler_hook` goes to `batch_labeler.drive` (Claude subagents via file rounds); a plain
`labeler(stream_text) -> action` may be passed instead (tests). Prior actions in later prompts are
the gold labels (teacher-forced). Points in `dropped_points` are excluded.

Recorded tool results, restores and prior actions in a trace are NOT replayed (ruling R14: search is
not configured and real sessions should avoid lookups; delegate/integrate/skip are evaluated on the
synthetic held-out set). The ignoring is loud: per trace the non-snapshot ops are counted by kind
(`tool`, `action`, `restore`, other), a warning goes to stderr, and `<out_path>.warnings.json` records
them (written only when there is something to report; a stale one is removed). A trace with zero
snapshots or zero recorded points is warned about the same way. `build_eval` still returns the row count.

Prompts are shrunk here with the 4-characters-per-token estimate (`SessionRun`), while the live app
fits with the real tokenizer, so streams near the 3,000-token cap can differ from live. No attempt is
made to re-render; `run_eval` counts `PromptTooLong` points separately and reports them.

Rows: `{point_id, session_id, stream_text, gold, condition, contract_fingerprint, rules_hash}` with
point_id `f"{session_id}:{index}"` and `gold` in canonical form (`schema.canonical_action`).
`condition.moment` is `after_pause`, `tool_result`, `followup`, `restart` or `just_typed` (chunk and
revision points). `condition.instruction_position` is 'unknown': it cannot be known blind, the
reviewer may fill it in the sheet.

Trace fingerprints: a trace contributes only its raw snapshots (`t_ms`, `text`, `typing`), replayed
through today's `SessionRun` and labelled under today's rules, and the snapshot sampling constants
did not change between contract v2.0 and the current one. So a trace recorded on any contract in
`TRACE_COMPATIBLE_FINGERPRINTS` (v2.0 and the current one) is accepted; the eval ROWS written here
always carry the current fingerprint, and `build_sft` keeps requiring the current one on rows.
"""

from __future__ import annotations

import json
import random
import re
import sys
import zlib
from pathlib import Path

from ..contract import Snapshot, contract_fingerprint
from ..schema import canonical_action
from .batch_labeler import AskRates, drive
from .labeler import TEACHER_RULES_HASH
from .points import Labeler, LabeledPoint, SessionRun

_ACTION = re.compile(r'<assistant_action after=\d+>(.*?)</assistant_action>', re.DOTALL)
_CURRENT = re.compile(r'<current_text>\n(.*?)\n</current_text>', re.DOTALL)
_MOMENT = {'pause': 'after_pause', 'tool': 'tool_result', 'followup': 'followup', 'restart': 'restart'}
# Contract fingerprints whose traces replay correctly today (TRACE inputs only; see the module docstring).
V2_0_FINGERPRINT = 'eb353b57a1ea8621169209b6d94a43996c963b7aabf378abfce0f4482f097d88'
TRACE_COMPATIBLE_FINGERPRINTS = frozenset({V2_0_FINGERPRINT, contract_fingerprint()})


def doc_len_bucket(text: str) -> str:
    n = len(text.split())
    return '<30' if n < 30 else '30-100' if n < 100 else '100-300' if n < 300 else '300+'


def _prior_mark_kind(stream_text: str) -> str:
    kind = 'none'
    for m in _ACTION.finditer(stream_text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get('action') == 'mark':
            kind = str(obj.get('kind', 'none'))
    return kind


def condition_of(trigger: str, stream_text: str, action: dict, session_kind: str = 'real') -> dict:
    if action.get('action') == 'mark':
        kind = str(action.get('kind', 'none'))
    elif action.get('action') == 'idle':
        kind = _prior_mark_kind(stream_text)
    else:
        kind = 'none'
    m = _CURRENT.search(stream_text)
    return {'moment': _MOMENT.get(trigger, 'just_typed'),
            'doc_len_bucket': doc_len_bucket(m.group(1) if m else ''),
            'entity_kind': kind, 'instruction_position': 'unknown', 'session_kind': session_kind}


def condition_for(p: LabeledPoint) -> dict:
    return condition_of(p.trigger, p.stream_text, p.action)


def _load(path: Path) -> dict:
    trace = json.loads(Path(path).read_text())
    if trace.get('fingerprint') not in TRACE_COMPATIBLE_FINGERPRINTS:
        raise ValueError(f'{Path(path).name}: trace fingerprint matches neither the current contract nor a '
                         f'compatible one (record it again on the current app)')
    return trace


def _trace_warnings(trace: dict) -> dict | None:
    ignored: dict[str, int] = {}
    for op in trace.get('ops') or []:
        kind = op.get('op', 'unknown')
        if kind != 'snapshot':
            ignored[kind] = ignored.get(kind, 0) + 1
    issues = []
    if not trace.get('snapshots'):
        issues.append('zero snapshots')
    if not trace.get('points'):
        issues.append('zero recorded points')
    if ignored:
        issues.append('non-snapshot ops not replayed: ' + ', '.join(f'{k}={n}' for k, n in sorted(ignored.items())))
    if not issues:
        return None
    return {'session_id': trace['session_id'], 'ignored_ops': ignored, 'snapshots': len(trace.get('snapshots') or []),
            'points': len(trace.get('points') or []), 'issues': issues}


def build_eval(trace_paths: list[Path], work_dir: Path, labeler_hook, out_path: Path,
               labeler: Labeler | None = None, ask_rates: AskRates | None = None, seed: int = 0) -> int:
    traces = [_load(p) for p in trace_paths]  # refuse before any labeling
    ids = [t['session_id'] for t in traces]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate session_id among traces')
    warnings = [w for t in traces if (w := _trace_warnings(t))]
    for w in warnings:
        print(f'WARNING trace {w["session_id"]}: ' + '; '.join(w['issues']), file=sys.stderr)
    runs = {}
    for t in traces:
        snaps = [Snapshot(at=s['t_ms'] / 1000, text=s['text'], typing=bool(s['typing'])) for s in t['snapshots']]
        runs[t['session_id']] = SessionRun(t['session_id'], [], random.Random(zlib.crc32(t['session_id'].encode())),
                                           snapshots=snaps)
    dropped: set[tuple[str, int]] = set()
    if labeler is not None:
        for run in runs.values():
            while (point := run.next_point()) is not None:
                run.answer(labeler(point.stream_text))
    else:
        res = drive(runs, Path(work_dir), labeler_hook, ask_rates=ask_rates, seed=seed)
        if res['unfinished']:
            raise RuntimeError(f'labeling unfinished for sessions: {res["unfinished"]}')
        dropped = {(d['session_id'], d['index']) for d in res['dropped_points']}
        dropped |= {(u['session_id'], u['index']) for u in res['unselected']}  # idle fillers, not gold
    fp = contract_fingerprint('v3')  # rows are labelled under the v3 contract
    rows = [{'point_id': f'{p.session_id}:{p.index}', 'session_id': p.session_id, 'stream_text': p.stream_text,
             'gold': canonical_action(p.action), 'condition': condition_for(p), 'contract_fingerprint': fp,
             'rules_hash': TEACHER_RULES_HASH}
            for sid in sorted(runs) for p in runs[sid].points if (p.session_id, p.index) not in dropped]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    side = out_path.with_name(out_path.name + '.warnings.json')
    if warnings:
        side.write_text(json.dumps(warnings, indent=1))
    else:
        side.unlink(missing_ok=True)
    out_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    return len(rows)
