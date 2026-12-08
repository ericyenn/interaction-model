"""Review items and DPO pairs from an on-policy rollout (plan 2026-12-02).

`review_items`: the points worth judging: every point where the model acted (executed or not), plus idle points
at a moment that could deserve an action under the DPO rules (a clause or sentence end, a comma, a pause, a tool
result, or a ready result waiting). Mid-clause idles are taken as right. Each item keeps the model's raw action.

`build_pairs`: the reviewer's corrections (item index -> the right action) become pairs (chosen = correction,
rejected = the model's action); items left uncorrected are agreements, sampled as anchor rows (no rejected
side) so they make up `anchor_share` of the set.
"""
from __future__ import annotations

import json
import random
import re

from ...schema import build_messages, canonical_action
from ..build_v4 import format_action
from ..checks import at_boundary
from .rollout import stream_key

VERSION = 'v4'
_TOOL = re.compile(r'source=tool ')
_PRIOR = re.compile(r'<assistant_action after=\d+>(.*?)</assistant_action>', re.S)


def _open_ready(stream_text: str) -> bool:
    """Some delegate has a result in the stream and is neither responded to nor skipped."""
    head = stream_text.split('<current_text>')[0]
    tools = set(re.findall(r'tool_id=(lookup_\d+)>', head))
    closed = set()
    for m in _PRIOR.finditer(head):
        try:
            a = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if a.get('action') in ('skip', 'respond'):
            closed.add(a.get('source'))
    return bool(tools - closed)


def worth_review(stream_text: str, trigger: str = '') -> bool:
    return trigger == 'tool' or at_boundary(stream_text, commas=True) or _open_ready(stream_text)


def review_items(points: list[dict], log: list[dict], splits: dict[str, str]) -> list[dict]:
    by_key = {x['key']: x for x in log}
    items = []
    for p in sorted(points, key=lambda p: (p['session_id'], p['index'])):
        entry = by_key.get(stream_key(p['stream_text']))
        if entry is None:
            continue
        raw = entry['raw']
        acted = raw is None or raw.get('action') != 'idle'
        if not acted and not worth_review(p['stream_text'], p.get('trigger', '')):
            continue
        items.append({'key': f"{p['session_id']}|{p['index']}", 'split': splits.get(p['session_id'], 'train'),
                      'stream_text': p['stream_text'], 'model': raw, 'executed': entry['executed'],
                      'problems': entry['problems'], 'probs': entry.get('probs')})
    return items


def _row(item: dict, chosen: dict, rejected: dict | None, kind: str) -> dict:
    return {'id': item['key'], 'kind': kind, 'split': item['split'],
            'prompt': build_messages(item['stream_text'], VERSION),
            'chosen': format_action(canonical_action(chosen, VERSION)),
            'rejected': format_action(canonical_action(rejected, VERSION)) if rejected else None}


def build_pairs(items: list[dict], corrections: dict[int, dict], anchor_share: float = 1 / 3,
                seed: int = 0) -> list[dict]:
    pairs, agree = [], []
    for n, item in enumerate(items):
        model = item['model']
        fix = corrections.get(n)
        if fix is not None and model is not None and canonical_action(fix, VERSION) != canonical_action(model, VERSION):
            pairs.append(_row(item, fix, model, 'pair'))
        elif fix is None and model is not None and item['executed']:
            agree.append(_row(item, model, None, 'anchor'))
    want = round(len(pairs) * anchor_share / (1 - anchor_share)) if anchor_share < 1 else len(agree)
    random.Random(seed).shuffle(agree)
    return pairs + agree[:want]


def eval_rows(items: list[dict], corrections: dict[int, dict]) -> list[dict]:
    """run_eval rows for the held-out sessions: gold = the reviewer's action (the model's own when uncorrected)."""
    out = []
    for n, item in enumerate(items):
        if item['split'] != 'eval':
            continue
        gold = corrections.get(n) or (item['model'] if item['model'] is not None and item['executed'] else None)
        if gold is None:
            continue
        sid, idx = item['key'].split('|')
        out.append({'point_id': f'{sid}:{idx}', 'session_id': sid, 'stream_text': item['stream_text'],
                    'gold': canonical_action(gold, VERSION), 'condition': {}})
    return out
