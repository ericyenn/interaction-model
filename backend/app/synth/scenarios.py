"""Scenario texts for synthetic sessions: coverage quotas, writer requests, import and validation.

The main path is file-based: `export_scenario_requests` writes one request file per category
(a writer prompt plus `n`, as jsonl); a writer subagent answers with one Scenario JSON per line;
`import_scenarios` validates and loads them. `write_scenarios` is the optional API path with the same
prompts. Tag fields (category, noise, split) are for coverage accounting only and are never shown to
the labeler. Importing this module must not import `llm` or the `anthropic` package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from .points import ToolScript

Position = Literal['start', 'middle', 'late', 'none']
POSITIONS = ('start', 'middle', 'late', 'none')
SPLITS = ('train', 'eval')
TOOL_STATUSES = ('lookup_ready', 'lookup_failed')


@dataclass
class Scenario:
    id: str
    category: str
    text: str
    instruction: str | None
    instruction_position: Position
    tools: list[ToolScript] = field(default_factory=list)
    noise: dict = field(default_factory=dict)
    split: Literal['train', 'eval'] = 'train'
    factors: dict = field(default_factory=dict)  # v3 grid only: {'group': ..., ...}; coverage accounting, never shown


# Pilot quotas (about 78 scenarios, about 300 decision points; entity marks reduced, lookups doubled). idle_long_document stays under 15%.
COVERAGE: dict[str, int] = {
    'mark_entity_date': 1, 'mark_entity_name': 1, 'mark_entity_amount': 1,
    'mark_entity_place': 1, 'mark_entity_time': 1,
    'mark_open_noun': 3, 'mark_literal_words': 3, 'mark_filler': 3, 'mark_hedge': 3,
    'mark_sweep_missed': 3, 'mark_lookalike_negative': 3,
    'mark_multi_target_pause': 3, 'mark_leftover_followup': 3,
    'quoted_instruction': 3, 'instruction_withdrawn': 3, 'incomplete_entity_negative': 2,
    'self_directed_question': 2, 'addressed_question_respond': 4,
    'lookup_need': 4, 'lookup_pending_no_duplicate': 3, 'lookup_ready_integrate': 4,
    'lookup_stale_skip': 4, 'lookup_failed': 4, 'lookup_paraphrased_integrate': 3,
    'idle_plain_prose': 3, 'idle_long_document': 5, 'noise_typos_revisions': 3, 'paste_document': 2,
}
LONG_DOC_SHARE = 0.15


def scaled(scale: float) -> dict[str, int]:
    out = {c: max(1, round(n * scale)) for c, n in COVERAGE.items()}
    cap = int(LONG_DOC_SHARE * sum(out.values()))
    while out['idle_long_document'] > max(1, cap):
        out['idle_long_document'] -= 1
        cap = int(LONG_DOC_SHARE * sum(out.values()))
    return out


def assign_splits(scenarios: list[Scenario], fraction: float = 0.15, seed: int = 0) -> list[Scenario]:
    """Copies with `split='eval'` for a deterministic `fraction` of the scenarios: a scenario is eval
    when the hash of `(seed, id)` falls under `fraction`, so the result does not depend on list order.
    `idle_long_document` is never made eval (the long-document cap is a training quota); a scenario
    already marked eval stays eval."""
    def unit(sid: str) -> float:
        return int.from_bytes(hashlib.sha256(f'split:{seed}:{sid}'.encode()).digest()[:8], 'big') / 2 ** 64
    return [s if s.split == 'eval' or s.category == 'idle_long_document' or unit(s.id) >= fraction
            else replace(s, split='eval') for s in scenarios]


# ---------- validation ----------

INSTRUCTED = ('mark_', 'quoted_instruction', 'instruction_withdrawn', 'incomplete_entity_negative')
WITHDRAWAL = re.compile(
    r"never\s*mind|nevermind|forget\s+(that|it)|scratch\s+that|ignore\s+that|disregard|cancel\s+that|"
    r"don'?t\s+(bother|underline|mark|highlight)|do\s+not\s+(bother|underline|mark|highlight)|"
    r"stop\s+(underlining|marking|highlighting)|no\s+need\s+to|leave\s+it|belay\s+that|actually\s+(don'?t|no)",
    re.I)
QUOTED = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)\'[^\']+\'(?!\w)')


_FOLD = str.maketrans({'\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"'})


def _norm(s: str) -> str:
    s = s.translate(_FOLD)
    return re.sub(r'\s+', ' ', s).strip().lower()


def _needs_instruction(category: str) -> bool:
    return category.startswith(INSTRUCTED)


def validate_scenario(s: Scenario) -> list[str]:
    p: list[str] = []
    if not s.id:
        p.append('empty id')
    if s.category == 'v3_grid':
        from .grid import validate_v3  # grid imports this module
        p += validate_v3(s)
    elif s.category == 'v4_reaction':
        if s.instruction or s.tools:
            p.append('v4_reaction scenarios carry no instruction and no tools')
    elif s.category == 'dpo':
        pass  # DPO round (plan 2026-12-02): reaction texts, lookup sessions and joined long/mixed sessions
    elif s.category not in COVERAGE:
        p.append(f'unknown category {s.category!r}')
    if not s.text or not s.text.strip():
        p.append('empty text')
    if s.split not in SPLITS:
        p.append(f'bad split {s.split!r}')
    if s.instruction_position not in POSITIONS:
        p.append(f'bad instruction_position {s.instruction_position!r}')
    has_ins = bool(s.instruction and s.instruction.strip())
    if _needs_instruction(s.category) and not has_ins:
        p.append('instruction missing')
    if has_ins and s.instruction_position == 'none':
        p.append('instruction given but position is none')
    text, ins = s.text or '', (s.instruction or '').strip()
    if has_ins and s.text and s.text.strip():
        ntext, nins = _norm(text), _norm(ins)
        if nins not in ntext:
            p.append('instruction text does not appear in text')
        elif s.category == 'quoted_instruction':
            if not any(nins in _norm(q) for q in QUOTED.findall(text)):
                p.append('quoted instruction is not inside quotation marks')
        elif s.category == 'instruction_withdrawn':
            tail = ntext[ntext.rfind(nins) + len(nins):]
            if not WITHDRAWAL.search(tail):
                p.append('no withdrawal after the instruction')
    if s.category.startswith('lookup_'):
        if not s.tools:
            p.append('lookup scenario needs a tools entry')
        for t in s.tools:
            if not t.trigger_query_contains or not t.result_text:
                p.append('tool needs trigger_query_contains and result_text')
            if t.status not in TOOL_STATUSES:
                p.append(f'bad tool status {t.status!r}')
        if s.category == 'lookup_failed' and s.tools and not any(t.status == 'lookup_failed' for t in s.tools):
            p.append('lookup_failed needs a tool with status lookup_failed')
    return p


# ---------- import ----------

def _from_row(row: Any, lineno: int) -> Scenario:
    if not isinstance(row, dict):
        raise ValueError('not a JSON object')
    known = {'id', 'category', 'text', 'instruction', 'instruction_position', 'tools', 'noise', 'split', 'factors'}
    extra = set(row) - known
    if extra:
        raise ValueError(f'unknown fields {sorted(extra)}')
    for req in ('category', 'text'):
        if req not in row:
            raise ValueError(f'missing field {req}')
    tools = []
    for t in row.get('tools') or []:
        if not isinstance(t, dict) or not set(t) <= {'trigger_query_contains', 'result_text', 'status', 'delay_s',
                                                      'arrive_after'}:
            raise ValueError('bad tools entry')
        tools.append(ToolScript(**t))
    ins = row.get('instruction')
    if not ins:
        row = {**row, 'instruction_position': 'none'}  # position is meaningless without an instruction
    noise = row.get('noise') or {}
    if not isinstance(noise, dict):
        raise ValueError('noise must be an object')
    factors = row.get('factors') or {}
    if not isinstance(factors, dict):
        raise ValueError('factors must be an object')
    if row['category'] == 'v3_grid' and not factors:
        raise ValueError('a v3_grid scenario needs factors')
    return Scenario(
        id=str(row.get('id') or f"{row['category']}_{lineno}"), category=row['category'],
        text=row['text'], instruction=ins if ins else None,
        instruction_position=row.get('instruction_position') or ('none' if not ins else 'middle'),
        tools=tools, noise=noise, split=row.get('split') or 'train', factors=factors)


def parse_scenarios(raw: str) -> tuple[list[Scenario], list[str]]:
    good: list[Scenario] = []
    bad: list[str] = []
    for n, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            s = _from_row(json.loads(line), n)
        except (ValueError, TypeError) as exc:
            bad.append(f'line {n}: {exc}')
            continue
        problems = validate_scenario(s)
        if problems:
            bad.append(f'line {n}: ' + '; '.join(problems))
        else:
            good.append(s)
    return good, bad


def import_scenarios(path: Path) -> tuple[list[Scenario], list[str]]:
    return parse_scenarios(Path(path).read_text())


# ---------- writer prompts ----------

FILLER_INVENTORY = (
    'Fillers (kind filler). Always fillers: um, umm, uh, uhh, er, erm, ah, hmm, hmmm, mm, "you know", '
    '"I mean". Context fillers, a filler only when used as filler and not as a real word: like, so, well, '
    'right, basically, actually, literally, just, really. Multi-word fillers are one span.')
HEDGE_INVENTORY = (
    'Hedges (kind hedge, only when the instruction asks for them): "I think", "maybe", "perhaps", '
    '"sort of", "kind of". Multi-word hedges are one span.')

SYSTEM = (
    'You write test inputs for a live writing assistant that watches a person type. Each scenario is the '
    'full final text a person types into an editor, optionally containing an instruction addressed to the '
    'assistant. Answer with JSON lines only: one JSON object per line, no prose, no code fences, no '
    'numbering.')

SCHEMA = (
    'Each line is one JSON object with these fields: "id" (short unique string), "category" (copy it '
    'exactly), "text" (the full final text exactly as the user would type it: lowercase, run-ons, typos, '
    'slang and missing punctuation if the voice demands it), "instruction" (the exact words of the '
    'instruction as they appear inside text, or null if none), "instruction_position" ("start", "middle", '
    '"late" or "none" for where in the text the instruction sits), "tools" (a list, empty unless the '
    'category needs lookups), "noise" (an object describing typos or revisions you added, may be empty), '
    '"split" ("train").')

CATEGORY_BRIEFS: dict[str, str] = {
    'mark_entity_date': 'The user asks the assistant to mark dates (for example "underline every date") '
                        'and then types text containing dates in varied formats.',
    'mark_entity_name': 'The user asks the assistant to mark people\'s names, then types text with names.',
    'mark_entity_amount': 'The user asks the assistant to mark money amounts or quantities, then types text with them.',
    'mark_entity_place': 'The user asks the assistant to mark places (cities, countries, venues), then types text with them.',
    'mark_entity_time': 'The user asks the assistant to mark times of day or durations, then types text with them.',
    'mark_open_noun': 'The user asks the assistant to mark any word of a class chosen by the user (fruits, animals, '
                      'colours, countries, tools, or a class you invent), then types text with several members.',
    'mark_literal_words': 'The user asks the assistant to mark specific literal words ("underline every \'maybe\' and '
                          '\'later\'"), then types text containing them, including near-misses that are not exact.',
    'mark_filler': 'The user asks the assistant to mark filler words as they type, then types text with fillers. '
                   + FILLER_INVENTORY,
    'mark_hedge': 'The user asks the assistant to mark hedging phrases, then types text with hedges. ' + HEDGE_INVENTORY,
    'mark_sweep_missed': 'The user gives a marking instruction and types several targets; one earlier target is '
                         'left unmarked until the user pauses, so the text should contain at least three targets '
                         'spread across the text.',
    'mark_lookalike_negative': 'The user asks to mark a class of words (for example filler words like "like" and '
                               '"so"), but the text uses lookalikes as real words: "like" as a verb ("i like pasta"), '
                               '"so" as a conjunction ("it rained so we left"). Also include some true uses.',
    'mark_multi_target_pause': 'The user types 3 to 8 targets of ONE kind (for example five dates or six names) '
                               'BEFORE the marking instruction arrives, then types the instruction (position "late") and '
                               'pauses, with at most a short phrase after it. Several targets are therefore visible '
                               'when the instruction lands, and the assistant should list them all in one action. '
                               'Keep the targets distinct and clearly of one kind.',
    'mark_leftover_followup': 'The user gives a marking instruction and a longer list of targets of one kind (8 to 12), '
                              'where one target is easy to miss: a string repeated several times, or a target hidden '
                              'inside a long sentence or next to punctuation. The assistant may mark most of them '
                              'first and needs a second pass for the leftover, so make the leftover real and '
                              'unambiguous when read carefully.',
    'quoted_instruction': 'The text contains an instruction-looking phrase that is only quoted, not addressed to '
                          'the assistant, for example: the sign said "underline the names". The instruction field '
                          'holds the quoted words and they MUST appear inside quotation marks in the text.',
    'instruction_withdrawn': 'The user gives an instruction, types some targets, then withdraws it ("never mind, '
                             'stop underlining", "scratch that"). The text MUST contain a withdrawal AFTER the '
                             'instruction, followed by more targets that should stay unmarked.',
    'incomplete_entity_negative': 'The user has an active marking instruction, and the text ends or pauses in the '
                                  'middle of an incomplete entity (for example "see you on the 3rd of" or '
                                  '"my friend Joh"), which must not be marked yet.',
    'self_directed_question': 'The user asks a question to themselves while typing ("what was that guy\'s name '
                              'again?", "hmm, is it Thursday?"), not addressed to the assistant. Instruction may be null.',
    'addressed_question_respond': 'The user asks the assistant a direct question that it can answer from its own '
                                  'knowledge without a lookup ("can you tell me what a haiku is?"). The question '
                                  'is the instruction.',
    'lookup_need': 'The user asks something that needs a web lookup the assistant cannot know. Provide a "tools" '
                   'entry that will answer it. The question is the instruction.',
    'lookup_pending_no_duplicate': 'The user asks for a lookup and keeps typing while it is pending, perhaps '
                                   'rephrasing the same need; the assistant must not issue a duplicate lookup. '
                                   'Provide a "tools" entry.',
    'lookup_ready_integrate': 'The user asks for a fact via lookup, the result arrives, and the user keeps typing '
                              'where the result is useful. Provide a "tools" entry whose result_text is a short '
                              'factual sentence.',
    'lookup_stale_skip': 'The user has a clear factual need that a lookup would answer, then changes direction or '
                         'supplies the answer before the result arrives, so the late result is no longer relevant. '
                         'Provide a "tools" entry.',
    'lookup_failed': 'The user has a clear factual need that a lookup would answer and the tool fails. The tools '
                     'entry must have "status": "lookup_failed" and a short error as result_text.',
    'lookup_paraphrased_integrate': 'The user asks for a lookup, then later retypes the same need in different words '
                                    'after the result arrived; the result should be reused. Provide a "tools" entry.',
    'idle_plain_prose': 'Ordinary prose (emails, notes, a diary entry) with no instruction at all. Instruction is '
                        'null and instruction_position is "none".',
    'idle_long_document': 'A long document of about 900 tokens (roughly 650 words) typed straight through, such as '
                          'an essay, report or story, with no instruction. Instruction null, position "none".',
    'noise_typos_revisions': 'Text with realistic typos and self-corrections (backspaced words, retyped phrases), '
                             'with or without an instruction. Describe the noise you added in "noise" '
                             '(for example {"typos": 4, "revisions": 2}).',
    'paste_document': 'The user begins by pasting a block of existing text (a few paragraphs, an email thread, '
                      'notes) and then types a short addition; an instruction, if present, comes after the paste.',
}

TOOL_ENTRY = ('{"trigger_query_contains": "<lowercase substring of the query the assistant would send>", '
              '"result_text": "<what the tool returns>", "status": "%s", "delay_s": %s}')
WARRANTED = ('The factual need must make a lookup clearly warranted: type it in full, BEFORE the topic changes, '
             'either as a complete direct question ("what year did the Suez Canal open?") or as an explicit '
             'sentence ("I need to find out the population of Lagos"). A vague musing or a half-sentence is '
             'not enough, and the question must be fully typed before anything else happens.')
LOOKUP_GUIDANCE: dict[str, str] = {
    'lookup_need': 'Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_ready', '2.5') + '. The user types the '
                   'need and has not yet received the result at the end of the text.',
    'lookup_pending_no_duplicate': 'Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_ready', '12')
                                   + ' with a LONG delay_s (8 to 15). The user types the need first, then keeps '
                                   'typing at least a couple more sentences so the result is still pending.',
    'lookup_ready_integrate': 'Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_ready', '2')
                              + ' with a SHORT delay_s (1.5 to 3). The user types the need and is still typing '
                              'when the result arrives, in a spot where the fact fits.',
    'lookup_stale_skip': WARRANTED + ' Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_ready', '12')
                         + ' with a LONG delay_s (12 to 15): the result arrives long after the need. Only AFTER the '
                         'need is typed, and before the result arrives, the user supplies the answer themselves, '
                         'deletes the topic or moves on, so the result is no longer needed.',
    'lookup_failed': WARRANTED + ' Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_failed', '2.5')
                     + ' whose result_text is a short error message ("search unavailable").',
    'lookup_paraphrased_integrate': 'Give one tools entry shaped ' + TOOL_ENTRY % ('lookup_ready', '2.5')
                                    + '. The result_text must be worded differently from the query and from '
                                    'how the user later retypes the need, so reuse requires matching meaning.',
}
NO_INSTRUCTION = ('idle_plain_prose', 'idle_long_document', 'self_directed_question')
MAX_PER_FILE = 25

VOICES = ('casual', 'messy with typos and slang', 'formal', 'terse', 'chatty and rambling', 'professional')


def build_writer_prompt(category: str, n: int, seed: int, part: int = 1) -> str:
    rng = random.Random(f'{seed}:{category}:{part}')
    plan = []
    for i in range(1, n + 1):
        voice = rng.choice(VOICES)
        pos = ('none' if category in NO_INSTRUCTION else 'late' if category == 'mark_multi_target_pause'
               else rng.choice(('start', 'middle', 'late')))
        plan.append(f'  {i}. voice: {voice}; instruction position: {pos}')
    parts = [
        f'Write exactly {n} scenarios for the category "{category}".',
        CATEGORY_BRIEFS[category],
        SCHEMA,
        'Vary the voices (casual, messy with typos and slang, formal), the topics and the wording of the '
        'instruction ("underline", "mark", "highlight", "flag", "circle" and plain phrasings), and its position. '
        'The instruction string must appear verbatim inside text. Write the complete final text the user types; '
        'do not describe it.',
        'Suggested plan per scenario (adapt if a position does not fit the category):\n' + '\n'.join(plan),
    ]
    if category.startswith('lookup_'):
        parts.append(LOOKUP_GUIDANCE[category])
    if category in ('mark_filler', 'mark_hedge'):
        parts.append(FILLER_INVENTORY if category == 'mark_filler' else HEDGE_INVENTORY)
    parts.append(f'Start every id with "{category}-{part:02d}-" so ids stay unique across files.')
    parts.append('Output JSON lines only.')
    return '\n\n'.join(parts)


def export_scenario_requests(out_dir: Path, scale: float, seed: int) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for category, n in scaled(scale).items():
        parts = [min(MAX_PER_FILE, n - i) for i in range(0, n, MAX_PER_FILE)]
        for part, size in enumerate(parts, 1):
            row = {'category': category, 'n': size, 'seed': seed, 'part': part, 'system': SYSTEM,
                   'prompt': build_writer_prompt(category, size, seed, part)}
            name = category if len(parts) == 1 else f'{category}.part{part:02d}'
            p = out_dir / f'{name}.jsonl'
            p.write_text(json.dumps(row) + '\n')
            paths.append(p)
    return paths


def write_scenarios(teacher: Any, category: str, n: int, seed: int, approved: bool = False) -> list[Scenario]:
    """Optional API path: same prompts, same validation as `import_scenarios`."""
    kw = {'approved': True} if approved else {}
    raw = teacher.complete(SYSTEM, build_writer_prompt(category, n, seed), max_tokens=min(32000, 1500 * n + 1000), **kw)
    good, _ = parse_scenarios(raw)
    return good


# ---------- CLI ----------

def scenario_to_json(s: Scenario) -> str:
    return json.dumps(asdict(s))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m app.synth.scenarios')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export')
    ex.add_argument('--pilot', action='store_true', help='pilot size (scale 1)')
    ex.add_argument('--scale', type=float, default=None)
    ex.add_argument('--out', default='data/synth/scenario_requests')
    ex.add_argument('--seed', type=int, default=0)
    ex.add_argument('--api', action='store_true', help='write via the API instead (prints estimate first)')
    ex.add_argument('--yes', action='store_true', help='with --api: actually spend')
    ex.add_argument('--approved', action='store_true', help='with --api --yes: the user approved a step over the limit')
    ex.add_argument('--model', default='claude-sonnet-5-5')
    ex.add_argument('--cap', type=float, default=25.0)
    im = sub.add_parser('import')
    im.add_argument('file')
    a = ap.parse_args(argv)

    if a.cmd == 'import':
        good, bad = import_scenarios(Path(a.file))
        print(f'{len(good)} valid, {len(bad)} rejected')
        for r in bad:
            print('  ' + r)
        return 0

    scale = a.scale if a.scale is not None else 1.0
    if not a.api:
        paths = export_scenario_requests(Path(a.out), scale, a.seed)
        print(f'wrote {len(paths)} request files to {a.out}')
        return 0
    return _api_export(a, scale)


def _api_export(a: argparse.Namespace, scale: float) -> int:
    from .spend import SpendLedger, estimate_cost
    quotas = scaled(scale)
    in_tok = sum((len(SYSTEM) + len(build_writer_prompt(c, n, a.seed))) // 4 + 1 for c, n in quotas.items())
    out_tok = sum(min(32000, 1500 * n + 1000) for n in quotas.values())
    est = estimate_cost(a.model, in_tok, out_tok)
    ledger = SpendLedger(Path('data/synth/spend.json'), cap_usd=a.cap)
    print(f'estimate: ${est:.2f} for {a.model} ({in_tok} input, up to {out_tok} output tokens); '
          f'spent so far ${ledger.spent:.2f}, cap ${a.cap:.2f}')
    if not a.yes:
        print('stopping: pass --yes to spend')
        return 0
    ledger.check(est, approved=a.approved)
    from .llm import Teacher  # imported only on the optional API path
    teacher = Teacher(a.model, ledger, Path('data/synth/raw_scenarios.jsonl'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c, n in quotas.items():
        got = write_scenarios(teacher, c, n, a.seed, approved=a.approved)
        (out / f'{c}.answers.jsonl').write_text(''.join(scenario_to_json(s) + '\n' for s in got))
        print(f'{c}: {len(got)}/{n} valid')
    return 0


if __name__ == '__main__':
    sys.exit(main())
