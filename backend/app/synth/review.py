"""Human review of labeled points: a spreadsheet-friendly CSV out, verdicts back in.

`points.jsonl` holds one JSON object per line: the `LabeledPoint` fields plus `point_id`
(`f"{session_id}:{index}"`) and optionally `excluded` and `contract_fingerprint`.

Downstream training must treat only `review` in ('ok', 'fixed') as reviewed, and must exclude
`review == 'fix_rejected'` points entirely: the reviewer said the gold action is wrong but the
proposed fix did not parse or pass `check_point`, so the old label is known bad (the row carries
`review_note` and `rejected_fix`). The same holds for `review == 'conflict'`: the verdict was `ok`
but a `fixed_action` was filled in, so it is unclear which the reviewer meant (a stderr warning names
the point ids). `excluded` points are kept unchanged and never trained on.

The sheet holds every non-idle point, every point failing `check_point`, every point whose trigger is
in `always_triggers` (default: follow-up points, whose idles teach stopping after the sweep) and a
sample of the other idle points.

The sheet shows what a person needs to judge a point in seconds (current text, the last three
events, earlier assistant actions, the gold action), not the raw stream markup.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from ..schema import canonical_action, mark_spans, parse_action
from .checks import _before_current_text, check_point, current_text_of, tool_results, ungrounded_terms

COLUMNS = ['point_id', 'session_id', 'trigger', 'current_text', 'recent_events', 'prior_actions',
           'gold_action', 'check_problems', 'flag', 'verdict', 'fixed_action']
RECENT_EVENTS = 3
SNIP = 70  # characters of an event or action text shown in a cell

_ITEM = re.compile(
    r'<stream_event index=(?P<index>\d+) t\+(?P<t>\d+)ms source=(?P<source>\w+) state=(?P<state>\w+) '
    r'revised=(?P<revised>\w+)(?: tool_id=(?P<tool_id>[^\s>]+)(?: status=(?P<status>[^\s>]+))?)?>\n(?P<text>.*?)\n</stream_event>'
    r'|<assistant_action after=(?P<after>\d+)>(?P<action>.*?)</assistant_action>',
    re.DOTALL)


def read_points(path: Path) -> list[dict]:
    out, seen = [], set()
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            p = json.loads(line)
            pid = _pid(p)
            if pid in seen:
                raise ValueError(f'duplicate point_id {pid!r} in {path}')
            seen.add(pid)
            out.append(p)
    return out


def _write_points(path: Path, points: list[dict]) -> None:
    Path(path).write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in points), encoding='utf-8')


def _pid(p: dict) -> str:
    return p.get('point_id') or f"{p['session_id']}:{p['index']}"


def _safe(text: str) -> str:
    """Stop spreadsheets reading a cell as a formula: prefix a space when it starts with = + - @ tab or CR."""
    return ' ' + text if text[:1] in ('=', '+', '-', '@', '\t', '\r') else text


def _snip(text: str, n: int = SNIP) -> str:
    text = ' '.join(text.split())
    return text if len(text) <= n else '…' + text[-(n - 1):]  # the tail is what just changed


def _parse(stream_text: str) -> tuple[list[dict], list[tuple[str, dict]]]:
    events, actions = [], []
    for m in _ITEM.finditer(_before_current_text(stream_text)):
        if m.group('action') is not None:
            try:
                obj = json.loads(m.group('action'))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                actions.append((m.group('after'), obj))
        else:
            events.append(m.groupdict())
    return events, actions


def _render_event(e: dict) -> str:
    if e['source'] == 'tool':
        return f'tool {e["tool_id"]}: "{_snip(e["text"])}"'
    t = f'[+{e["t"]}ms]'
    if e['state'] == 'paused':
        return f'{t} PAUSED'
    rev = ' (revised)' if e['revised'] == 'true' else ''
    return f'{t} {e["source"]}{rev}: "{_snip(e["text"])}"'


def _render_action(after: str, a: dict) -> str:
    name = a.get('action', '?')
    detail = ', '.join(mark_spans(a)) or a.get('task') or a.get('reason') or ''
    ids = ' '.join(x for x in (a.get('id'), a.get('source')) if x)
    return f'after {after}: {name}' + (f' {ids}' if ids else '') + (f' "{_snip(str(detail), 40)}"' if detail else '')


def review_flag(stream_text: str, action: dict) -> str:
    """`respond_while_active` for a respond given while the latest user event is active (the interrupt
    exception: only right when the user's text contradicts the result), else ''."""
    if action.get('action') != 'respond':
        return ''
    if action.get('text') and ungrounded_terms(action['text'], tool_results(stream_text).get(action.get('source'), ''),
                                               current_text_of(stream_text)):
        return 'ungrounded_reply'
    users = [e for e in _parse(stream_text)[0] if e['source'] == 'user']
    return 'respond_while_active' if users and users[-1]['state'] == 'active' else ''


def _row(p: dict, problems: list[str]) -> dict:
    events, actions = _parse(p['stream_text'])
    return {
        'point_id': _pid(p), 'session_id': p['session_id'], 'trigger': p['trigger'],
        'current_text': _safe(current_text_of(p['stream_text'])),
        'recent_events': _safe('\n'.join(_render_event(e) for e in events[-RECENT_EVENTS:])),
        'prior_actions': _safe('\n'.join(_render_action(a, o) for a, o in actions)),
        'gold_action': _safe(json.dumps(p['action'], ensure_ascii=False)),
        'check_problems': _safe('; '.join(problems)), 'flag': review_flag(p['stream_text'], p['action']),
        'verdict': '', 'fixed_action': '',
    }


ALWAYS_TRIGGERS = ('followup',)


def _select(points_path: Path, idle_sample: float, seed: int,
            always_triggers: tuple[str, ...] = ALWAYS_TRIGGERS) -> list[tuple[dict, list[str]]]:
    keep: list[tuple[dict, list[str]]] = []
    idle: list[tuple[dict, list[str]]] = []
    for p in read_points(points_path):
        if p.get('excluded'):
            continue
        problems = check_point(p['stream_text'], p['action'])
        if problems or p['action'].get('action') != 'idle' or p.get('trigger') in always_triggers:
            keep.append((p, problems))
        else:
            idle.append((p, problems))
    idle.sort(key=lambda x: _pid(x[0]))  # file order must not matter
    n = min(len(idle), round(idle_sample * len(idle)))
    keep += random.Random(seed).sample(idle, n)
    keep.sort(key=lambda x: (x[0]['session_id'], x[0]['index']))
    return keep


def export_review(points_path: Path, out_csv: Path, idle_sample: float = 0.15, seed: int = 0,
                  always_triggers: tuple[str, ...] = ALWAYS_TRIGGERS) -> int:
    """Write the review sheet; returns the number of rows. Points whose trigger is in `always_triggers`
    are always included, idle or not."""
    rows = [_row(p, pr) for p, pr in _select(points_path, idle_sample, seed, always_triggers)]
    with open(out_csv, 'w', newline='', encoding='utf-8-sig') as f:  # BOM so spreadsheets read UTF-8
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def review_load(points_path: Path, idle_sample: float = 0.15, seed: int = 0,
                always_triggers: tuple[str, ...] = ALWAYS_TRIGGERS) -> dict[str, int]:
    """Rows per session the sheet would hold: the reviewer's workload."""
    load: dict[str, int] = defaultdict(int)
    for p, _ in _select(points_path, idle_sample, seed, always_triggers):
        load[p['session_id']] += 1
    return dict(sorted(load.items()))


def ingest_review(points_path: Path, reviewed_csv: Path, out_path: Path) -> dict[str, int]:
    """Apply verdicts. Rejected fixes are marked in-band (`review: 'fix_rejected'`) and also listed
    in `<out_path>.fix_rejected.json`. `id_mismatch_warning` is 1 when unknown ids suggest the
    spreadsheet rewrote point_ids (also printed to stderr)."""
    with open(reviewed_csv, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [(h or '').strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in ('point_id', 'verdict') if c not in reader.fieldnames]
        if missing:
            raise ValueError(f'reviewed csv is missing column(s): {", ".join(missing)}')
        sheet = {}
        for r in reader:
            pid = (r['point_id'] or '').strip()
            if pid:  # Excel can save comma-only rows
                sheet[pid] = r
    points = read_points(points_path)
    ids = {_pid(p) for p in points}
    counts = dict.fromkeys(['ok', 'fixed', 'dropped', 'unreviewed', 'not_in_sheet', 'fix_rejected', 'conflict',
                            'unknown', 'excluded', 'id_mismatch_warning'], 0)
    conflicts: list[str] = []
    counts['unknown'] = sum(1 for k in sheet if k not in ids)
    rejected: list[dict] = []
    out: list[dict] = []
    for p in points:
        pid = _pid(p)
        p = {**p, 'point_id': pid}
        if p.get('excluded'):
            counts['excluded'] += 1
            out.append(p)
            continue
        row = sheet.get(pid)
        if row is None:
            counts['not_in_sheet'] += 1
            out.append({**p, 'review': 'unreviewed'})
            continue
        verdict = (row.get('verdict') or '').strip().lower()
        if verdict == 'ok' and (row.get('fixed_action') or '').strip():
            counts['conflict'] += 1
            conflicts.append(pid)
            out.append({**p, 'review': 'conflict'})
        elif verdict == 'ok':
            counts['ok'] += 1
            out.append({**p, 'review': 'ok'})
        elif verdict == 'drop':
            counts['dropped'] += 1
        elif verdict == 'fix':
            raw = row.get('fixed_action') or ''
            fixed = parse_action(raw, 'v3')
            problems = check_point(p['stream_text'], fixed) if fixed else ['fixed_action is not a valid action JSON']
            if problems:
                reason = '; '.join(problems)
                counts['fix_rejected'] += 1
                rejected.append({'point_id': pid, 'fixed_action': raw, 'reason': reason})
                out.append({**p, 'review': 'fix_rejected', 'review_note': reason, 'rejected_fix': raw})
            else:
                counts['fixed'] += 1
                out.append({**p, 'action': canonical_action(fixed, 'v3'), 'review': 'fixed'})
        else:  # empty or unrecognised verdict
            counts['unreviewed'] += 1
            out.append({**p, 'review': 'unreviewed'})
    _write_points(out_path, out)
    if conflicts:
        print(f'WARNING: {len(conflicts)} points have verdict ok and a fixed_action, kept as review "conflict" '
              f'(not trained): {", ".join(conflicts)}', file=sys.stderr)
    report = Path(str(out_path) + '.fix_rejected.json')
    if rejected:
        report.write_text(json.dumps(rejected, ensure_ascii=False, indent=2), encoding='utf-8')
    elif report.exists():
        report.unlink()
    if counts['unknown'] and counts['ok'] + counts['fixed'] + counts['dropped'] < len(sheet):
        counts['id_mismatch_warning'] = 1
        print(f'WARNING: {counts["unknown"]} sheet point_ids are unknown; the spreadsheet may have '
              'rewritten ids (e.g. 1:2 read as a time). Check the sheet before trusting this ingest.',
              file=sys.stderr)
    return counts


def review_stats(points_path: Path) -> dict[str, dict[str, int]]:
    """Per gold action: reviewed (ok or fixed), unreviewed, fix_rejected and excluded counts."""
    stats: dict[str, dict[str, int]] = {}
    for p in read_points(points_path):
        s = stats.setdefault(p['action'].get('action', '?'),
                             {'reviewed': 0, 'unreviewed': 0, 'fix_rejected': 0, 'excluded': 0})
        if p.get('excluded'):
            s['excluded'] += 1
        elif p.get('review') in ('ok', 'fixed'):
            s['reviewed'] += 1
        elif p.get('review') == 'fix_rejected':
            s['fix_rejected'] += 1
        else:
            s['unreviewed'] += 1
    return stats
