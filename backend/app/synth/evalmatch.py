"""Match the rows of an old eval file to a rebuilt one, to show the user only the gold that changed.

Point ids and indices shift once follow-up points exist, so rows are matched by
`(session_id, whitespace-normalised current_text of the stream)`. Several rows of a session can
show the same text (a chunk and the pause after it, a mark and its follow-ups): those are paired in
file order, and follow-up rows (`condition.moment == 'followup'`) are paired only with follow-up rows,
so a follow-up added by the rebuild comes out as `new` instead of displacing the pause row.

`match_rows(old, new)` returns `{'same': [...], 'changed': [...], 'new': [...], 'missing': [...]}`:
`same` and `changed` hold `{'old': row, 'new': row}` pairs (`changed`: the canonical gold differs),
`new` the unmatched new rows and `missing` the unmatched old rows, each in file order.
"""

from __future__ import annotations

from ..schema import canonical_action
from .checks import current_text_of


def _keys(rows: list[dict]) -> list[tuple]:
    seen: dict[tuple, int] = {}
    keys = []
    for r in rows:
        base = (r['session_id'], ' '.join(current_text_of(r['stream_text']).split()),
                (r.get('condition') or {}).get('moment') == 'followup')
        seen[base] = seen.get(base, -1) + 1
        keys.append((*base, seen[base]))
    return keys


def _gold(row: dict):
    try:
        return canonical_action(row['gold'])
    except ValueError:
        return row['gold']


def match_rows(old_rows: list[dict], new_rows: list[dict]) -> dict[str, list]:
    new_by_key = dict(zip(_keys(new_rows), new_rows))
    out: dict[str, list] = {'same': [], 'changed': [], 'new': [], 'missing': []}
    matched = set()
    for key, old in zip(_keys(old_rows), old_rows):
        new = new_by_key.get(key)
        if new is None:
            out['missing'].append(old)
            continue
        matched.add(key)
        out['same' if _gold(old) == _gold(new) else 'changed'].append({'old': old, 'new': new})
    out['new'] = [r for k, r in zip(_keys(new_rows), new_rows) if k not in matched]
    return out
