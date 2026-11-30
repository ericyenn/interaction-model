"""v4 SFT mix: balanced reaction/idle points from the v4 runs + sft_v3b replay re-wrapped in the v4 prompt + general rows.

Train = selected v4 train points (reactions with joy/fear capped, an equal number of idle points weighted towards
holds) + every sft_v3b interaction train row with its system prompt swapped for `SYSTEM_PROMPT_V4` (stream and
target unchanged) + `general_n` general rows. Eval = the same selection over the v4 eval split + the sft_v3b eval
rows re-wrapped the same way. A train text that is also an eval text (same normalized scenario text) is dropped.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from ..schema import SYSTEM_PROMPT_V4, build_messages, canonical_action, format_action
from .checks import at_boundary

CAPS = {'joy': 0.24, 'fear': 0.24}  # share of the selected reactions; other emotions are kept whole
IDLE_BUCKETS = (('after_reaction', 0.25), ('typing_hold', 0.30), ('paused_mid', 0.20))  # the rest: 'other'
_STATE = re.compile(r'source=user state=(\w+)')
_PRIOR_BC = re.compile(r'<assistant_action after=\d+>\{"action": "backchannel"')


def _norm(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text.lower()).split())


def idle_bucket(stream_text: str) -> str:
    """Why an idle point is useful: right after a reaction, a hold while typing at a boundary, a pause mid-clause."""
    head = stream_text.split('<current_text>')[0]
    states = _STATE.findall(head)
    state = states[-1] if states else ''
    if _PRIOR_BC.search(head):
        return 'after_reaction'
    if state == 'active' and at_boundary(stream_text):
        return 'typing_hold'
    if state == 'paused' and not _ends_sentence(stream_text):
        return 'paused_mid'
    return 'other'


def _ends_sentence(stream_text: str) -> bool:
    cur = stream_text.split('<current_text>\n')[-1].split('\n</current_text>')[0].rstrip()
    return bool(re.search(r'[.!?;:…]["\'”’)\]]*$', cur))


def select_points(points: list[dict], seed: int = 0) -> list[dict]:
    """Reactions (joy and fear each capped at CAPS of the selection) plus as many idle points, bucket-weighted."""
    rng = random.Random(seed)
    react = [p for p in points if p['action']['action'] == 'backchannel']
    idle = [p for p in points if p['action']['action'] == 'idle']
    by_emo: dict[str, list[dict]] = {}
    for p in react:
        by_emo.setdefault(p['action']['emotion'], []).append(p)
    kept = [p for e, ps in by_emo.items() if e not in CAPS for p in ps]
    n_total = round(len(kept) / (1 - sum(CAPS.values())))
    for e, share in CAPS.items():
        ps = sorted(by_emo.get(e, []), key=lambda p: p['point_id'])
        rng.shuffle(ps)
        kept += ps[:round(n_total * share)]
    buckets: dict[str, list[dict]] = {}
    for p in sorted(idle, key=lambda p: p['point_id']):
        buckets.setdefault(idle_bucket(p['stream_text']), []).append(p)
    for ps in buckets.values():
        rng.shuffle(ps)
    want, chosen = len(kept), []
    for name, share in IDLE_BUCKETS:
        chosen += buckets.get(name, [])[:round(want * share)]
    rest = [p for name in ('after_reaction', 'typing_hold', 'paused_mid', 'other')
            for p in buckets.get(name, []) if p not in chosen]
    rng.shuffle(rest)
    chosen += rest[:max(0, want - len(chosen))]
    return kept + chosen


def chat_row(point: dict, kind: str, tag: str = 'v4_reaction', **extra) -> dict:
    gold = canonical_action(point['action'], 'v4')
    return {'id': point['point_id'], 'kind': kind, 'tag': tag,
            'messages': build_messages(point['stream_text'], 'v4') + [{'role': 'assistant', 'content': format_action(gold)}],
            'rules_hash': point.get('rules_hash'), **extra}


def rewrap_v4(row: dict) -> dict:
    """A v3b chat row under the v4 system prompt; the stream and the target are unchanged."""
    msgs = [dict(m) for m in row['messages']]
    if msgs[0]['role'] != 'system':
        raise ValueError(f'row {row.get("id")} has no system message')
    msgs[0]['content'] = SYSTEM_PROMPT_V4
    return {**row, 'messages': msgs, 'replay': 'sft_v3b'}


def drop_eval_texts(train: list[dict], eval_: list[dict], text_of: dict[str, str]) -> tuple[list[dict], int]:
    """Train points whose scenario text (normalized) is also an eval scenario text are dropped."""
    eval_texts = {_norm(text_of[p['session_id']]) for p in eval_}
    kept = [p for p in train if _norm(text_of[p['session_id']]) not in eval_texts]
    return kept, len(train) - len(kept)


def mix_report(rows: list[dict]) -> dict:
    acts = Counter()
    emos = Counter()
    for r in rows:
        if r['kind'] == 'general':
            acts['general'] += 1
            continue
        a = json.loads(r['messages'][-1]['content'])
        acts[a['action']] += 1
        if a['action'] == 'backchannel':
            emos[a['emotion']] += 1
    return {'actions': dict(acts), 'emotions': dict(emos)}


def load_points(run_dirs: list[Path]) -> list[dict]:
    """Points of the v4 runs, without the sessions listed in each run's flagged_sessions.json."""
    out = []
    for d in run_dirs:
        bad = set(json.loads((d / 'flagged_sessions.json').read_text())) if (d / 'flagged_sessions.json').exists() else set()
        for line in (d / 'points.jsonl').read_text().splitlines():
            if line.strip():
                p = json.loads(line)
                if p['session_id'] not in bad and not p.get('excluded'):
                    out.append(p)
    return out


_EVENT_BLOCK = re.compile(r'<stream_event [^>]*>\n.*?\n</stream_event>\n', re.S)


def shrink_stream(stream_text: str, pin_first: int = 3) -> str:
    """Drop the oldest unpinned event block, as StreamBuilder.render does when a prompt is over the cap: prior
    action lines stay where they are (after the nearest kept event below) and the full `<current_text>` is kept."""
    head, sep, tail = stream_text.partition('<current_text>')
    blocks = list(_EVENT_BLOCK.finditer(head))
    if not blocks:
        raise ValueError('no event left to drop')
    b = blocks[pin_first] if len(blocks) > pin_first else blocks[0]
    return head[:b.start()] + head[b.end():] + sep + tail


def fit_stream(stream_text: str, fits, pin_first: int = 3) -> str:
    """Shrink until `fits(stream_text)`; unchanged when it already fits."""
    while not fits(stream_text):
        stream_text = shrink_stream(stream_text, pin_first)
    return stream_text
