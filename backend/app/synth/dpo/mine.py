"""Rule-mined DPO pairs from an on-policy rollout (plan 2026-12-02, round 2).

The hand review of round 1 showed that most of sft_v41's mistakes follow a few mechanical patterns, so they can be
labeled from the stream and the scenario's own structure, at every point of a rollout, without reading each one:

- `not_executable`: a speak or skip the app would drop (the result has not arrived, or the lookup is already
  answered or skipped) -> idle.
- `speak_on_topic`: a result is ready, the user is still in the part of the session that asked for it, and a
  clause, comma or pause has come since the result arrived -> speak it (the first `SPEAK_POINTS` such points).
- `skip_moved`: a result is still open but the user has typed well into the next part of a joined session ->
  skip it (the first such point, and any later point where the model speaks it). Speaking an on-topic result
  comes first when both apply.
- `sadness_wait`: a sadness reaction in the middle of a sentence -> idle (sadness waits for the sentence end).
- `joke_early`: a reaction to a joke before its punchline has started -> idle.

Only parts whose request stands (v3 `fate` stands or contradicted, a good result, addressed to the assistant) get
`speak_on_topic`; withdrawn, self-answered and two-in-flight requests are left to the hand review. Missing or
wrong reactions are not mined: which emotion a moment carries is a reader's judgment (labels never come from
dataset emotion tags), so those stay in the hand review.

Speak candidates carry `text: None`; `fill` writes it with the reference model.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..checks import at_boundary, current_text_of

SPEAK_POINTS = 2          # speak_on_topic pairs per lookup (the first eligible point and the next one)
MOVED_MARGIN = 15         # chars into the next part before a result counts as stale
SPEAK_FATES = ('stands', 'contradicted')

_EVENT = re.compile(r'<stream_event index=(?P<index>\d+) t\+\d+ms source=(?P<source>\w+) state=(?P<state>\w+) '
                    r'revised=\w+(?: tool_id=(?P<tool_id>[^\s>]+)(?: status=\S+?)?)?>\n(?P<text>.*?)\n</stream_event>'
                    r'|<assistant_action after=\d+>(?P<action>.*?)</assistant_action>', re.DOTALL)
_PUNCT = re.compile(r'[.!?;:,…]')


@dataclass
class Part:
    start: int
    end: int
    kind: str                       # lookup | react | joke | horror
    speakable: bool = False         # a standing request with a good result
    results: tuple[str, ...] = ()   # the tool results this part's requests return
    punch_start: int | None = None  # jokes: where the punchline begins


@dataclass
class Point:
    current: str
    state: str                                        # state of the latest user event
    results: dict[str, tuple[int, str]] = field(default_factory=dict)   # lookup id -> (order, result text)
    closed: set[str] = field(default_factory=set)     # responded to or skipped
    typed_after: dict[str, str] = field(default_factory=dict)          # lookup id -> user text since its result
    last_bc_emotion: str | None = None


def parse_point(stream_text: str) -> Point:
    head = stream_text[:stream_text.rfind('<current_text>')] if '<current_text>' in stream_text else stream_text
    p = Point(current=current_text_of(stream_text), state='')
    order = 0
    for m in _EVENT.finditer(head):
        if m.group('action') is not None:
            try:
                a = json.loads(m.group('action'))
            except json.JSONDecodeError:
                continue
            if isinstance(a, dict) and a.get('action') in ('respond', 'skip') and a.get('source'):
                p.closed.add(a['source'])
            continue
        if m.group('source') == 'tool' and m.group('tool_id'):
            p.results[m.group('tool_id')] = (order, m.group('text').strip())
            p.typed_after[m.group('tool_id')] = ''
            order += 1
        elif m.group('source') == 'user':
            p.state = m.group('state')
            for k in p.typed_after:
                p.typed_after[k] += m.group('text') + ('\x00' if m.group('state') == 'paused' else '')
    return p


def parts_of(scenario: dict, sources: dict[str, dict]) -> list[Part]:
    """Char spans of the session's parts: one part, or one per joined source session (joined with one space)."""
    text, f = scenario['text'], scenario.get('factors', {})
    group = f.get('group')
    froms = f.get('from') if isinstance(f.get('from'), list) else None
    if not froms:
        kind = {'joke': 'joke', 'horror': 'horror', 'react': 'react'}.get(group, 'lookup')
        return [_part(0, len(text), kind, f, [t['result_text'] for t in scenario.get('tools', [])], text)]
    out, pos = [], 0
    for sid in froms:
        src = sources.get(sid)
        if src is None:   # a reaction text joined into a mixed session: the rest up to the next source part
            nxt = next((sources[s]['text'].strip() for s in froms[froms.index(sid) + 1:] if s in sources), None)
            end = text.find(nxt, pos) - 1 if nxt else len(text)
            out.append(Part(pos, max(pos, end), 'react'))
            pos = end + 1
            continue
        body = src['text'].strip()
        at = text.find(body, pos)
        at = pos if at < 0 else at
        out.append(_part(at, at + len(body), 'lookup', src.get('factors', {}),
                         [t['result_text'] for t in src.get('tools', [])], body))
        pos = at + len(body) + 1
    return out


def _part(start, end, kind, factors, results, body) -> Part:
    speakable = (kind == 'lookup' and factors.get('fate', 'stands') in SPEAK_FATES
                 and factors.get('quality', 'answers') == 'answers' and factors.get('addressee', 'assistant') == 'assistant')
    punch = None
    if kind == 'joke':
        cut = max(body.rfind(' / '), max((m.end() for m in re.finditer(r'[.!?]\s', body[:-1])), default=-1))
        punch = start + cut if cut > 0 else None
    return Part(start, end, kind, speakable, tuple(results), punch)


def _part_at(parts: list[Part], pos: int) -> int:
    for i, pt in enumerate(parts):
        if pos <= pt.end + 1:
            return i
    return len(parts) - 1


def _part_of_result(parts: list[Part], result: str) -> int | None:
    for i, pt in enumerate(parts):
        if any(result.strip() == r.strip() for r in pt.results):
            return i
    return None


def mine_point(stream_text: str, raw: dict | None, executed: bool, parts: list[Part],
               spoken_count: dict[str, int]) -> tuple[dict, str] | None:
    """(chosen action, rule) when a rule says the model's action at this point is wrong; None otherwise.
    `spoken_count` (per lookup id, for this session) limits speak_on_topic pairs and is updated here."""
    p = parse_point(stream_text)
    cursor = len(p.current)
    here = _part_at(parts, cursor)
    open_ = sorted(((o, lid, txt) for lid, (o, txt) in p.results.items() if lid not in p.closed))
    kind = (raw or {}).get('action')

    # a ready result, still on topic, with a clause, comma or pause since it arrived
    for _, lid, txt in open_:
        i = _part_of_result(parts, txt)
        if i is None or i != here or not parts[i].speakable:
            continue
        since = p.typed_after.get(lid, '')
        if not (_PUNCT.search(since) or '\x00' in since):
            continue
        if kind == 'respond' and raw.get('source') == lid and executed:
            return None
        if spoken_count.get(lid, 0) >= SPEAK_POINTS:
            break
        if kind == 'idle' or (raw is not None and not executed):
            spoken_count[lid] = spoken_count.get(lid, 0) + 1
            return {'action': 'respond', 'source': lid, 'text': None}, 'speak_on_topic'
        break

    # a result left open after the user has moved on to a later part (once per lookup, and whenever it is spoken)
    for _, lid, txt in open_:
        i = _part_of_result(parts, txt)
        if i is not None and i < len(parts) - 1 and cursor >= parts[i + 1].start + MOVED_MARGIN and here > i:
            if kind == 'skip' and raw.get('source') == lid and executed:
                return None
            first = f'skip:{lid}' not in spoken_count
            spoken = kind == 'respond' and raw.get('source') == lid
            if (first and kind in ('idle', 'respond')) or spoken or (raw is not None and not executed and first):
                spoken_count[f'skip:{lid}'] = 1
                return {'action': 'skip', 'source': lid, 'reason': 'user moved on to something else'}, 'skip_moved'
            break

    if raw is not None and not executed and kind != 'idle':
        return {'action': 'idle'}, 'not_executable'
    if kind == 'backchannel' and executed:
        if raw.get('emotion') == 'sadness' and p.state != 'paused' and not at_boundary(stream_text):
            return {'action': 'idle'}, 'sadness_wait'
        pt = parts[here]
        if pt.kind == 'joke' and pt.punch_start is not None and cursor < pt.punch_start:
            return {'action': 'idle'}, 'joke_early'
    return None


def mine(points: list[dict], log_by_key: dict[str, dict], scenarios: dict[str, dict],
         sources: dict[str, dict], key_fn) -> list[dict]:
    """Candidates over every rollout point, in session order: {key, session_id, index, stream_text, raw,
    chosen, rule}. Points the log does not cover are skipped."""
    out, counts, parts_cache = [], {}, {}
    for pt in sorted(points, key=lambda p: (p['session_id'], p['index'])):
        sc = scenarios.get(pt['session_id'])
        entry = log_by_key.get(key_fn(pt['stream_text']))
        if sc is None or entry is None:
            continue
        parts = parts_cache.setdefault(sc['id'], parts_of(sc, sources))
        found = mine_point(pt['stream_text'], entry['raw'], entry['executed'], parts,
                           counts.setdefault(sc['id'], {}))
        if found:
            chosen, rule = found
            out.append({'key': f"{pt['session_id']}|{pt['index']}", 'session_id': pt['session_id'],
                        'index': pt['index'], 'split': sc.get('split', 'train'), 'group': sc['factors'].get('group'),
                        'stream_text': pt['stream_text'], 'raw': entry['raw'], 'chosen': chosen, 'rule': rule})
    return out

# A completion that did not parse has no rejected side to pair with, so it is never mined.
