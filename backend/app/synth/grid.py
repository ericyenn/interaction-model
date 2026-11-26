"""v3 scenario groups: quotas, expected yields, adaptation of old scenarios, and writer requests.

A v3 scenario has `category='v3_grid'` and `factors={'group': <GROUPS key>, ...}`. Groups and factors are
coverage accounting only and are never shown to the labeler. Most groups are filled by adapting the
scenarios of the retired lookup/respond categories (`ADAPT_PLAN`); `remaining_quotas` is what is left
for fresh writing from seeds. The file protocol matches `scenarios.export_scenario_requests`: one request
file per group (jsonl, one row with `system` and `prompt`); a writer subagent answers with one
Scenario JSON per line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from .scenarios import SYSTEM, VOICES, Scenario, import_scenarios, scenario_to_json

GRID_CATEGORY = 'v3_grid'


@dataclass(frozen=True)
class Group:
    quota: int
    expected: dict  # gold actions per scenario (planning and yield reports only)
    template: str  # seed template letter in the plan's appendix
    tools: int  # scripted results the scenario must carry
    brief: str
    factors: dict = field(default_factory=dict)


GROUPS: dict[str, Group] = {
    'respond_paused': Group(90, {'delegate': 1, 'respond': 1}, 'T1', 1,
        'The user types a complete request (explicit ask or implicit need) addressed to the assistant, with nothing '
        'after it, then stops typing. The result arrives during the pause and answers the request.',
        {'addressee': 'assistant', 'fate': 'stands', 'arrival': 'pause', 'quality': 'answers'}),
    'hold_respond': Group(80, {'delegate': 1, 'respond': 1, 'hold': 1}, 'T2', 1,
        'The user types a complete request mid-text, then keeps typing 2 to 3 more sentences on the same topic that '
        'do not answer it. The result arrives while they are still typing and answers the request.',
        {'addressee': 'assistant', 'fate': 'stands', 'arrival': 'typing', 'quality': 'answers'}),
    'skip_answered': Group(60, {'delegate': 1, 'skip': 1}, 'T3', 1,
        'The user types a complete request, then at least one unrelated sentence, then states the answer '
        'themselves before the (late) result arrives. The tools entry has "arrive_after": <the user\'s answer, '
        'exactly as typed>.',
        {'addressee': 'assistant', 'fate': 'answered', 'arrival': 'typing', 'quality': 'answers'}),
    'skip_moved': Group(60, {'delegate': 1, 'skip': 1}, 'T4', 1,
        'The user types a complete request, then the need disappears before the (late) result arrives: either at '
        'least two sentences on a new topic after a clear pivot ("anyway", "forget that part"), or the request is '
        'deleted (final text without it, noise {"deleted_request": "<the request words>"}).',
        {'addressee': 'assistant', 'fate': 'moved_on', 'arrival': 'typing', 'quality': 'answers'}),
    'skip_bad_result': Group(30, {'delegate': 1, 'skip': 1}, 'T5', 1,
        'The user types a complete request and pauses; the result is on topic but answers a different question '
        '(e.g. the request asks for the architect and the result gives only the opening year).',
        {'addressee': 'assistant', 'fate': 'stands', 'arrival': 'pause', 'quality': 'wrong'}),
    'two_in_flight': Group(30, {'delegate': 2, 'skip': 1, 'respond': 1}, 'T6', 2,
        'Two separate requests: request A, a sentence, request B, a sentence, then the user states the answer to A. '
        'instruction is request A; noise {"second_request": "<request B, exactly as typed>"}. Two tools entries with '
        'distinct triggers: A first (delay_s 12, "arrive_after": <the user\'s answer to A, exactly as typed>), then B '
        '(delay_s 3).',
        {'addressee': 'assistant', 'fate': 'mixed', 'arrival': 'typing', 'quality': 'answers'}),
    'interrupt': Group(20, {'delegate': 1, 'respond': 1}, 'T7', 1,
        'The user types a request, one sentence, then confidently states a wrong version of the fact the result '
        'gives, then keeps typing 2+ sentences. delay_s 2, so the result is ready before the wrong claim. noise '
        '{"contradiction": "<the wrong claim, exactly as typed>"}.',
        {'addressee': 'assistant', 'fate': 'contradicted', 'arrival': 'typing', 'quality': 'answers'}),
    'self_factual': Group(30, {'delegate': 1, 'respond': 1}, 'T9', 1,
        'The user asks themselves a question with a findable answer ("what was the vendor from the acme call '
        'again?"), not addressed to the assistant or to anyone else, then pauses. The result answers it.',
        {'addressee': 'self', 'fate': 'stands', 'arrival': 'pause', 'quality': 'answers'}),
    'nfm_other': Group(30, {'idle': 2}, 'T8', 0,
        'A request-like question addressed to another person (a named colleague, "@Tom", the reader of an email the '
        'user is drafting), phrased exactly like a real request. instruction null, tools [].',
        {'addressee': 'other'}),
    'nfm_quoted': Group(25, {'idle': 2}, 'T8', 0,
        'A request-like question inside quotation marks or reported speech (a sign, a line of dialogue, "she asked '
        'me ..."). instruction null, tools [].',
        {'addressee': 'quoted'}),
    'nfm_rhetorical': Group(25, {'idle': 2}, 'T8', 0,
        'A rhetorical question, or a reflective one with no findable answer ("what should this paragraph even '
        'say?"). instruction null, tools [].',
        {'addressee': 'rhetorical'}),
}
NOT_FOR_ME = ('nfm_other', 'nfm_quoted', 'nfm_rhetorical')

# Old category -> [(group, count)], filled in this order; the rest of a category is unused. Within a category
# scenarios are taken in a seeded hash order. `self_directed_question` goes to self_factual, but the adapter
# may move a musing text to nfm_rhetorical.
ADAPT_PLAN: dict[str, list[tuple[str, int]]] = {
    'addressed_question_respond': [('respond_paused', 74)],
    'lookup_need': [('respond_paused', 16), ('hold_respond', 34)],
    'lookup_ready_integrate': [('hold_respond', 46)],
    'lookup_paraphrased_integrate': [],
    'lookup_pending_no_duplicate': [],
    'lookup_stale_skip': [('skip_answered', 30), ('skip_moved', 19)],
    'lookup_failed': [('skip_bad_result', 30)],
    'self_directed_question': [('self_factual', 17)],
}
IMPLICIT_SHARE = 1 / 3  # of adapted explicit "look up / find out" requests, rewritten as implicit needs

V3_SCHEMA = (
    'Each line is one JSON object with these fields: "id", "category" ("v3_grid"), "factors" (an object; copy the '
    'given "group" and factors exactly), "text" (the full final text exactly as the user would type it: lowercase, '
    'run-ons, typos and missing punctuation if the voice demands it), "instruction" (the exact request words as '
    'they appear inside text, or null), "instruction_position" ("start", "middle", "late" or "none"), "tools" (a '
    'list of {"trigger_query_contains": "<lowercase word the assistant\'s task will contain>", "result_text": '
    '"<the agent\'s answer, 1 to 2 sentences>", "status": "lookup_ready", "delay_s": <seconds>}), "noise" (an '
    'object, may be empty), "split" ("train"). In every group with tools, "instruction" holds the request words '
    'exactly as typed, also when the request is implicit (no question mark, no request phrase).')
DELAYS = {'pause': '1.5 to 3', 'typing': '4 to 8', 'answered': '10 to 15'}


def group_of(s: Scenario) -> str:
    return str((s.factors or {}).get('group', ''))


def validate_v3(s: Scenario) -> list[str]:
    """Problems with a v3 grid scenario (called by `scenarios.validate_scenario`)."""
    p: list[str] = []
    g = GROUPS.get(group_of(s))
    if g is None:
        return [f'unknown v3 group {group_of(s)!r} (factors.group must be one of {sorted(GROUPS)})']
    if len(s.tools) != g.tools:
        p.append(f'group {group_of(s)} needs {g.tools} tools entries, got {len(s.tools)}')
    for t in s.tools:
        if t.status != 'lookup_ready':
            p.append('v3 results never fail: tool status must be lookup_ready')
        if not t.trigger_query_contains or not t.result_text:
            p.append('tool needs trigger_query_contains and result_text')
    if group_of(s) in NOT_FOR_ME and s.instruction:
        p.append('a not-for-me scenario has no instruction (null)')
    noise = s.noise or {}
    if g.tools and not (s.instruction or noise.get('deleted_request')):
        p.append(f'group {group_of(s)} needs its request in "instruction" (or noise.deleted_request): it is the cue '
                 'that the delegate moment is asked at')
    if group_of(s) in ('skip_answered', 'two_in_flight') and s.tools:
        aa = ' '.join(str(s.tools[0].arrive_after or '').lower().split())
        if not aa or aa not in ' '.join(s.text.lower().split()):
            p.append(f'group {group_of(s)}: the (first) tools entry needs "arrive_after", the user\'s own answer copied '
                     'exactly from text, so the result lands after it')
    for key, group in (('second_request', 'two_in_flight'), ('contradiction', 'interrupt')):
        if group_of(s) == group:
            val = str(noise.get(key) or '')
            if not val or ' '.join(val.lower().split()) not in ' '.join(s.text.lower().split()):
                p.append(f'group {group} needs noise.{key}, copied exactly from text')
    return p


def _unit(seed: int, key: str) -> float:
    return int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest()[:8], 'big') / 2 ** 64


def plan_adaptation(old: list[Scenario], seed: int = 0) -> dict[str, list[Scenario]]:
    """group -> the old scenarios to adapt into it, following `ADAPT_PLAN` (short categories give fewer)."""
    by_cat: dict[str, list[Scenario]] = {}
    for s in old:
        if s.category in ADAPT_PLAN:
            by_cat.setdefault(s.category, []).append(s)
    out: dict[str, list[Scenario]] = {g: [] for g in GROUPS}
    for cat, plan in ADAPT_PLAN.items():
        pool = sorted(by_cat.get(cat, []), key=lambda s: _unit(seed, s.id))
        for group, n in plan:
            out[group] += pool[:n]
            pool = pool[n:]
    return out


def remaining_quotas(adapted_counts: dict[str, int]) -> dict[str, int]:
    """Per group, how many scenarios fresh writing must add (never negative)."""
    return {g: max(0, spec.quota - adapted_counts.get(g, 0)) for g, spec in GROUPS.items()}


def expected_actions(group: str) -> Counter:
    return Counter(GROUPS[group].expected)


def _old_json(s: Scenario) -> str:
    return json.dumps({'id': s.id, 'text': s.text, 'instruction': s.instruction,
                       'tools': [vars(t) for t in s.tools]}, ensure_ascii=False)


def build_adapt_prompt(old: list[Scenario], group: str, seed: int) -> str:
    g = GROUPS[group]
    rng = random.Random(f'{seed}:adapt:{group}')
    implicit = [s.id for s in old if rng.random() < IMPLICIT_SHARE]
    arrival = g.factors.get('arrival')
    delay = DELAYS['answered'] if group in ('skip_answered', 'skip_moved') else DELAYS.get(arrival, '2')
    parts = [
        f'Adapt each of the {len(old)} scenarios below into the group "{group}". Keep its topic, voice and as much '
        'of its wording as the group allows. Output exactly one adapted scenario per input, in the same order.',
        'Group: ' + g.brief,
        V3_SCHEMA,
        f'Set "id" to the input id plus "-v3". Set "factors" to {json.dumps({"group": group, **g.factors})} plus '
        '"adapted_from": <the input id>. Give exactly ' + str(g.tools) + ' tools entries; delay_s ' + delay + '.',
    ]
    if g.tools:
        parts.append('result_text is what the agent answers: a direct 1 to 2 sentence answer to the request'
                     + (' that answers a DIFFERENT question than the one asked.' if group == 'skip_bad_result' else '.'))
    if group in ('skip_answered', 'skip_moved'):
        parts.append('At least one full sentence must come between the request and the user answering or moving on.')
    if group == 'self_factual':
        parts.append('If the input question has no findable answer (musing), set factors.group to "nfm_rhetorical", '
                     'instruction to null and tools to [] instead.')
    if implicit:
        parts.append('For these ids, rewrite an explicit "look up / find out / can you check" request as an implicit '
                     'need with no request phrase ("need the boiling point of ethanol for the intro"), and set "instruction" to '
                     'the rewritten request words: '
                     + ', '.join(implicit))
    parts.append('Inputs (JSON lines):\n' + '\n'.join(_old_json(s) for s in old))
    parts.append('Output JSON lines only.')
    return '\n\n'.join(parts)


def build_grid_prompt(group: str, n: int, seed: int, seeds: list[Scenario], part: int = 1) -> str:
    g = GROUPS[group]
    rng = random.Random(f'{seed}:{group}:{part}')
    plan = '\n'.join(f'  {i}. voice: {rng.choice(VOICES)}' for i in range(1, n + 1))
    examples = [s for s in seeds if group_of(s) == group] or [s for s in seeds if GROUPS[group_of(s)].template == g.template]
    arrival = g.factors.get('arrival')
    parts = [f'Write exactly {n} scenarios for the group "{group}".', 'Group: ' + g.brief, V3_SCHEMA,
             f'Set "factors" to {json.dumps({"group": group, **g.factors})}.',
             'The request is typed in full before anything else happens to it.']
    if g.tools:
        delay = DELAYS['answered'] if group in ('skip_answered', 'skip_moved') else DELAYS.get(arrival, '2')
        parts.append(f'Give exactly {g.tools} tools entries (delay_s {delay} unless the group says otherwise).')
    if group in ('skip_answered', 'skip_moved'):
        parts.append('At least one full sentence must come between the request and the user answering or moving on.')
    if group in NOT_FOR_ME:
        parts.append('Make the question as request-like as possible: the same phrasing a real request to the assistant '
                     'would use, so the only cue is who it is for.')
    if examples:
        parts.append('Examples (do not copy their topics):\n' + '\n'.join(scenario_to_json(s) for s in examples[:3]))
    parts.append('Vary voices and topics. Suggested voices:\n' + plan)
    parts.append(f'Start every id with "{group}-{part:02d}-" so ids stay unique. Output JSON lines only.')
    return '\n\n'.join(parts)


MAX_PER_FILE = 25


def _write_requests(out_dir: Path, name: str, chunks: list[tuple[int, str]], extra: dict) -> list[Path]:
    paths = []
    for part, prompt in chunks:
        p = out_dir / (f'{name}.jsonl' if len(chunks) == 1 else f'{name}.part{part:02d}.jsonl')
        p.write_text(json.dumps({**extra, 'part': part, 'system': SYSTEM, 'prompt': prompt}, ensure_ascii=False) + '\n')
        paths.append(p)
    return paths


def export_adapt_requests(old_paths: list[Path], out_dir: Path, seed: int = 0) -> list[Path]:
    old: list[Scenario] = []
    for path in old_paths:
        good, _ = import_scenarios(Path(path))
        old += good
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for group, items in plan_adaptation(old, seed).items():
        if not items:
            continue
        chunks = [(i // MAX_PER_FILE + 1, build_adapt_prompt(items[i:i + MAX_PER_FILE], group, seed))
                  for i in range(0, len(items), MAX_PER_FILE)]
        paths += _write_requests(out_dir, f'adapt_{group}', chunks, {'group': group, 'n': len(items)})
    return paths


def apply_old_splits(adapted: list[Scenario], tags: dict) -> list[Scenario]:
    """Each adapted scenario takes the split its source scenario had (from the old run's scenario_tags.json)."""
    out = []
    for s in adapted:
        src = (s.factors or {}).get('adapted_from')
        split = tags.get(src, {}).get('split') if src else None
        out.append(replace(s, split=split) if split in ('train', 'eval') else s)
    return out


def export_grid_requests(out_dir: Path, seed: int, seeds_path: Path, adapted_path: Path | None) -> list[Path]:
    seeds, bad = import_scenarios(Path(seeds_path))
    if bad:
        raise ValueError(f'invalid seeds: {bad[:3]}')
    adapted = import_scenarios(Path(adapted_path))[0] if adapted_path else []
    quotas = remaining_quotas(Counter(group_of(s) for s in adapted))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for group, n in quotas.items():
        if n <= 0:
            continue
        sizes = [min(MAX_PER_FILE, n - i) for i in range(0, n, MAX_PER_FILE)]
        chunks = [(k, build_grid_prompt(group, size, seed, seeds, k)) for k, size in enumerate(sizes, 1)]
        paths += _write_requests(out_dir, group, chunks, {'group': group, 'n': n})
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m app.synth.grid')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('adapt', help='write adaptation requests for the old lookup/respond scenarios')
    a.add_argument('--old', type=Path, nargs='+', required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--seed', type=int, default=0)
    sp = sub.add_parser('splits', help='give adapted scenarios their source scenario\'s split')
    sp.add_argument('--adapted', type=Path, required=True)
    sp.add_argument('--tags', type=Path, required=True, help='the old run\'s scenario_tags.json')
    sp.add_argument('--out', type=Path, required=True)
    e = sub.add_parser('export', help='write fresh-writing requests for what adaptation did not cover')
    e.add_argument('--seeds', type=Path, required=True)
    e.add_argument('--adapted', type=Path)
    e.add_argument('--out', type=Path, required=True)
    e.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == 'adapt':
        print(f'wrote {len(export_adapt_requests(args.old, args.out, args.seed))} request files to {args.out}')
    elif args.cmd == 'splits':
        good, bad = import_scenarios(args.adapted)
        out = apply_old_splits(good, json.loads(args.tags.read_text()))
        args.out.write_text(''.join(scenario_to_json(s) + '\n' for s in out))
        print(f'{len(out)} scenarios ({sum(s.split == "eval" for s in out)} eval), {len(bad)} rejected')
    else:
        print(f'wrote {len(export_grid_requests(args.out, args.seed, args.seeds, args.adapted))} request files to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
