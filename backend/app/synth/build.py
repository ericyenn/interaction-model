"""Dataset build: scenarios -> labeled points (`generate`), then the SFT mix (`build_sft`).

generate: loads imported scenarios, runs each through `SessionRun` (typing simulator keystrokes,
the app's own StreamBuilder), drives file-based labeling rounds (`batch_labeler.drive`), writes
  points.jsonl        review.py row shape (+ `point_id`, `excluded`, `contract_fingerprint`, `rules_hash`); labeled
                      points the driver dropped are written with `excluded: true`
  scenario_tags.json  session_id -> {category, split, noise}; tags are for accounting only, they never
                      enter points.jsonl and the labeler never saw them
  report.json         counts by category, action, trigger, token lengths, dropped reasons, ...

Token counter: `SessionRun` subtracts `PROMPT_OVERHEAD_TOKENS` from the prompt cap itself, so the
counter handed to it must count the STREAM TEXT ONLY. `real_stream_counter()` does that (full prompt
minus the empty-stream prompt) when the Qwen tokenizer loads offline from the local cache; otherwise
None and the points.py default (4 characters per token) is used.

build_sft: reviewed points -> chat-format train jsonl (+ eval jsonl), mixed with general data. With
`out_eval_rows` (CLI `--out-eval-rows`) the held-out synthetic split is also written in `run_eval`'s
eval-row shape (`{point_id, session_id, stream_text, gold, condition, contract_fingerprint, rules_hash}`,
canonical gold, `condition.session_kind = 'synthetic'`), so `run_eval` can score it.
Rules: `excluded`, `review == 'fix_rejected'` and `review == 'conflict'` points never train (unreviewed
non-idle points do: ruling 13 as amended); a point whose
`contract_fingerprint` differs from the current one makes the whole build refuse; so do rows
(points and real eval) labelled under different teacher rules (`rules_hash`, `labeler.TEACHER_RULES_HASH`)
or without a hash, unless `allow_mixed_rules` (`--allow-mixed-rules`); the result reports the hash used; a session whose
text equals or near-duplicates an eval session is removed whole (`dedupe_against_eval`; without a
real-trace eval this is skipped with a warning); idle is trimmed (never upsampled) towards half of the
interaction points, never trimming follow-up idles; long documents are capped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from ..contract import contract_fingerprint
from ..schema import build_messages, canonical_action, format_action, mark_spans
from .batch_labeler import ANSWERS, AskRates, BoundaryCtx, WindowCtx, drive
from .checks import current_text_of, is_hold
from .evalset import condition_of
from .labeler import TEACHER_RULES_HASH, V2_RULES_HASH, rules_hash_for
from .points import PROMPT_CAP_TOKENS, PROMPT_OVERHEAD_TOKENS, SessionRun, estimate_tokens
from .review import read_points
from .scenarios import COVERAGE, LONG_DOC_SHARE, assign_splits, import_scenarios, scaled
from .typing_sim import DEFAULT_PROFILE, TypingProfile, calibrated_profile, paste_keystroke, simulate_keystrokes

TRAIN_USD_PER_MTOK = 1.177
EPOCHS = 2
LONG_DOC_TOKENS = 2000  # a point is a long document above this many stream tokens
IDLE_TRIGGER_SHARE = 0.55  # above this, idle is downsampled
IDLE_TARGET_SHARE = 0.5
IDLE_LOW, IDLE_HIGH = 0.40, 0.60  # assert_coverage band
COVERAGE_MIN_SHARE = 0.70
NO_ROBOTS = 'HuggingFaceH4/no_robots'
TRACE_DIR = Path(__file__).resolve().parents[3] / 'data' / 'synth' / 'traces'  # real /trace exports, repo-root relative
NON_MARK_MIN_SHARE = 0.10  # of non-idle points
FOLLOWUP_MIN_SHARE = 0.05  # of points

Counter_ = Callable[[str], int]


def rng_for(seed: int, key: str) -> random.Random:
    return random.Random(f'{seed}:{key}')


def _hash_key(seed: int, key: str) -> int:
    return zlib.crc32(f'{seed}:{key}'.encode())


# ---------- token counter ----------

def _load_renderer():
    """Qwen renderer from the local cache only. Raises when it cannot load without the network."""
    saved = {k: os.environ.get(k) for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    try:
        from ..budget import TRAINED_BASE_MODEL
        from ..trained_policy import get_renderer
        return get_renderer(TRAINED_BASE_MODEL)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def real_stream_counter() -> Counter_ | None:
    """Stream-only token counter (full prompt minus the empty-stream prompt), or None if offline load fails."""
    try:
        renderer = _load_renderer()
        from ..trained_policy import PREFILL

        def full(text: str) -> int:
            return len(renderer.build_generation_prompt(build_messages(text), prefill=PREFILL).to_ints())

        base = full('')

        def count(text: str) -> int:
            return max(0, full(text) - base) if text else 0
        count('probe text')
    except Exception as exc:  # any failure: never reach for the network
        print(f'token counter: chars/4 estimate (Qwen tokenizer not available offline: {type(exc).__name__})')
        return None
    print('token counter: Qwen tokenizer from local cache (stream text only)')
    return count


# ---------- generate ----------

PASTE_AT_S = 0.3  # when a paste_document scenario's block lands
PASTE_GAP_S = 1.0  # between the paste and typing (or between the typed instruction and the paste)


DELETE_AFTER_S = 3.0  # a deleted request sits this long before it is backspaced (a decision can fire first)
_SENTENCE_END = re.compile(r'[.!?](\s|$)|\n')


def _deleted_request_keystrokes(text: str, request: str, profile: TypingProfile,
                                rng: random.Random) -> list[tuple[float, str]]:
    """The text's first sentence, then the request typed after it, left for DELETE_AFTER_S, backspaced word
    by word, then the rest of the text: the final state is `text` and the request appears only in between."""
    m = _SENTENCE_END.search(text)
    cut = m.end() if m else len(text)
    head, rest = text[:cut], text[cut:]
    sep = '' if not head or head[-1].isspace() else ' '
    out = simulate_keystrokes(head, profile, rng)
    t = out[-1][0] if out else 0.0
    typed = simulate_keystrokes(request.strip() + ' ', profile, rng, start=t)
    out += [(tt, head + sep + st) for tt, st in typed]
    t = (out[-1][0] if out else 0.0) + DELETE_AFTER_S
    words = (request.strip() + ' ').split(' ')
    for k in range(len(words) - 1, -1, -1):
        t += rng.uniform(0.15, 0.35)
        out.append((t, head + sep + ' '.join(words[:k]) + (' ' if k else '')))
    out.append((t + 0.3, head))
    if rest:
        more = simulate_keystrokes(rest, profile, rng, start=t + 0.8)
        out += [(tt, head + st) for tt, st in more]
    if out[-1][1] != text:
        out.append((out[-1][0] + 0.01, text))
    return out


def scenario_keystrokes(s, profile: TypingProfile, rng: random.Random) -> list[tuple[float, str]]:
    """Keystrokes for a scenario: typed with the typing simulator, except `paste_document`, which is
    pasted. With the instruction at the start, the text through the end of the instruction is typed and
    the rest pasted in one keystroke; otherwise the text before the instruction is pasted in one
    keystroke and the rest typed after it. With no instruction (or one not found in the text) the whole
    text is one paste."""
    deleted = (getattr(s, 'noise', None) or {}).get('deleted_request')
    if deleted:
        return _deleted_request_keystrokes(s.text, str(deleted), profile, rng)
    if s.category != 'paste_document':
        return simulate_keystrokes(s.text, profile, rng)
    text, ins = s.text, (s.instruction or '').strip()
    i = text.find(ins) if ins else -1
    if ins and i < 0:
        i = text.lower().find(ins.lower())
    if i < 0:
        return [paste_keystroke(text, PASTE_AT_S)]
    if s.instruction_position == 'start':
        end = i + len(ins)
        typed = simulate_keystrokes(text[:end], profile, rng)
        if end >= len(text):
            return typed
        return typed + [paste_keystroke(text, (typed[-1][0] if typed else 0.0) + PASTE_GAP_S)]
    if i == 0:
        return simulate_keystrokes(text, profile, rng)
    block = text[:i]
    typed = simulate_keystrokes(text[i:], profile, rng, start=PASTE_AT_S + PASTE_GAP_S)
    return [paste_keystroke(block, PASTE_AT_S)] + [(t, block + state) for t, state in typed]

def _stats(values: list[int]) -> dict:
    if not values:
        return {'n': 0, 'min': 0, 'mean': 0.0, 'p95': 0, 'max': 0}
    v = sorted(values)
    return {'n': len(v), 'min': v[0], 'mean': round(sum(v) / len(v), 1),
            'p95': v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)], 'max': v[-1]}


def generate(pilot: bool, seed: int, out_dir: Path, scenarios_path: Path, labeler_hook: Callable[[Path], Path],
             work_dir: Path | None = None, token_counter: Counter_ | None = None,
             profile: TypingProfile | None = None,
             scale: float = 1.0, overwrite: bool = False, ask_rates: AskRates | None = None,
             resume: bool = False, eval_fraction: float = 0.15, max_items: int = 40,
             ask_mode: str = 'rates', version: str = 'v3', rules: str = '') -> Path | None:
    """Simulate, label and write `points.jsonl`, `scenario_tags.json`, `report.json` in `out_dir`.

    Only a selected subset of points is asked (`ask_rates`, default `AskRates()`; `AskRates.everything()`
    asks all); unselected points are answered idle for stream continuity and are not written.

    `profile=None` calibrates the typing profile from `data/synth/traces/*.json` when there are traces
    (else `DEFAULT_PROFILE`); pass `DEFAULT_PROFILE` to force the default. The profile used is
    recorded in `report.json`.

    A directory holding an earlier run is refused unless `overwrite` (delete that run's files) or
    `resume` (continue it: answers logged in `<work_dir>/answers.jsonl` replay locally, see
    `batch_labeler.drive`). The scenarios file is imported and checked before anything is deleted.

    When no scenario is marked `split: eval`, `scenarios.assign_splits(eval_fraction, seed)` picks the
    held-out synthetic split (`eval_fraction=0` disables); the split counts go to `report.json`."""
    if overwrite and resume:
        raise ValueError('pass either overwrite or resume, not both')
    ask_rates = ask_rates if ask_rates is not None else AskRates()
    out_dir = Path(out_dir)
    work_dir = Path(work_dir) if work_dir else out_dir / 'rounds'
    quotas = dict(COVERAGE) if pilot else scaled(scale)
    scenarios, bad = import_scenarios(scenarios_path)  # validated before _clear_stale deletes anything
    if not scenarios:
        raise ValueError(f'no valid scenarios in {scenarios_path}: {bad[:3]}')
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError('duplicate scenario ids')
    if ask_mode not in ('rates', 'window', 'boundary', 'all'):
        raise ValueError(f'unknown ask_mode {ask_mode!r}')
    if version not in ('v3', 'v4'):
        raise ValueError(f'generate writes v3 or v4 labels, not {version!r}')
    grid = any(s.category == 'v3_grid' for s in scenarios)
    if grid:  # adapted scenarios keep their source's split; fresh ones are split by hash
        fresh = {s.id for s in scenarios if not s.factors.get('adapted_from')}
        split_fresh = {s.id: s for s in assign_splits([s for s in scenarios if s.id in fresh], eval_fraction, seed)} \
            if eval_fraction else {}
        scenarios = [split_fresh.get(s.id, s) for s in scenarios]
        assigned = bool(eval_fraction)
    else:
        assigned = bool(eval_fraction) and not any(s.split == 'eval' for s in scenarios)
        if assigned:
            scenarios = assign_splits(scenarios, eval_fraction, seed)
    short = _coverage_dry_check(scenarios, quotas)
    if short:
        print(f'coverage dry check: {len(short)} categories have fewer scenarios than '
              f'{COVERAGE_MIN_SHARE:.0%} of their quota (e.g. {short[0]}); expected for a focused run')
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        _clear_stale(out_dir, work_dir, overwrite)
    count = token_counter if token_counter is not None else real_stream_counter()
    profile_source = 'custom'
    if profile is None:
        profile = calibrated_profile(TRACE_DIR)
        profile_source = 'default' if profile == DEFAULT_PROFILE else 'calibrated'
    elif profile == DEFAULT_PROFILE:
        profile_source = 'default'

    runs = {s.id: SessionRun(s.id, scenario_keystrokes(s, profile, rng_for(seed, s.id)),
                             rng_for(seed, 'latency:' + s.id), s.tools, token_counter=count, version=version)
            for s in scenarios}
    windows = None
    if ask_mode == 'boundary':
        windows = {s.id: BoundaryCtx() for s in scenarios}
    if ask_mode == 'window':
        from .grid import NOT_FOR_ME, group_of
        windows = {s.id: WindowCtx.for_scenario(s.text, s.instruction, s.noise, group_of(s) in NOT_FOR_ME)
                   for s in scenarios}
    result = drive(runs, work_dir, labeler_hook, max_items=max_items,
                   ask_rates=None if ask_mode == 'all' else ask_rates,  # all: every point is asked (policy rollouts)
                   seed=seed, resume=resume, windows=windows, version=version, rules=rules)
    if result.get('pending_round'):  # step mode: stop here; resume once the round's labels exist
        print(f'round ready: {result["pending_round"]}\n  write labels to: '
              f'{Path(result["pending_round"]).with_suffix(".labels.jsonl")}', flush=True)
        return None
    unselected = {(u['session_id'], u['index']) for u in result['unselected']}
    dropped = {(d['session_id'], d['index']) for d in result['dropped_points']}
    tags = {s.id: {'category': s.category, 'split': s.split, 'noise': s.noise,
                   **({'factors': s.factors} if s.factors else {})} for s in scenarios}
    fp = contract_fingerprint(version)

    rows = []
    for sid, run in runs.items():
        for p in run.points:
            if (sid, p.index) in unselected:
                continue
            rows.append({**asdict(p), 'point_id': f'{sid}:{p.index}', 'excluded': (sid, p.index) in dropped,
                         'contract_fingerprint': fp, 'rules_hash': rules_hash_for(version)})
    (out_dir / 'points.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                                          encoding='utf-8')
    (out_dir / 'scenario_tags.json').write_text(json.dumps(tags, ensure_ascii=False, indent=1), encoding='utf-8')
    report = make_report(rows, tags, runs, result, quotas, bad, count or estimate_tokens,
                         counter_name='real' if token_counter is None and count else
                         ('injected' if token_counter else 'chars/4'))
    report['profile'] = {'source': profile_source, **asdict(profile)}
    report['ask_mode'] = ask_mode
    report['version'] = version
    if grid:
        report['yield'] = yield_report(rows, tags)
    splits = Counter(s.split for s in scenarios)
    report['splits'] = {'train': splits.get('train', 0), 'eval': splits.get('eval', 0), 'assigned': assigned,
                        'eval_fraction': eval_fraction}
    (out_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return out_dir / 'points.jsonl'


def yield_report(rows: list[dict], tags: dict) -> dict:
    """Per v3 group: sessions, expected gold actions (from `grid.GROUPS`) and labeled ones; holds count
    separately as `hold` (they are also idles)."""
    from .grid import expected_actions
    out: dict[str, dict] = {}
    for sid, t in tags.items():
        group = (t.get('factors') or {}).get('group')
        if group:
            g = out.setdefault(group, {'sessions': 0, 'expected': Counter(), 'labeled': Counter()})
            g['sessions'] += 1
            g['expected'].update(expected_actions(group))
    for r in rows:
        group = (tags.get(r['session_id'], {}).get('factors') or {}).get('group')
        if group and not r.get('excluded'):
            out[group]['labeled'][r['action'].get('action', '?')] += 1
            if is_hold(r['stream_text'], r['action']):
                out[group]['labeled']['hold'] += 1
    return {g: {'sessions': v['sessions'], 'expected': dict(v['expected']), 'labeled': dict(v['labeled'])}
            for g, v in sorted(out.items())}


OUTPUT_FILES = ('points.jsonl', 'report.json', 'scenario_tags.json')


def _coverage_dry_check(scenarios: list, quotas: dict[str, int]) -> list[str]:
    """Categories with fewer scenarios than COVERAGE_MIN_SHARE of their quota (a note, never a refusal)."""
    have = Counter(s.category for s in scenarios)
    return [f'{c}: {have.get(c, 0)} of {q}' for c, q in quotas.items() if have.get(c, 0) < COVERAGE_MIN_SHARE * q]


def _clear_stale(out_dir: Path, work_dir: Path, overwrite: bool) -> None:
    """Refuse to reuse a directory holding an earlier run (its round labels would be consumed by
    point_id). With `overwrite`, delete exactly those files (output files, round_*.jsonl, *.labels.jsonl,
    the answers log)."""
    stale = [out_dir / n for n in OUTPUT_FILES if (out_dir / n).exists()]
    if work_dir.is_dir():
        stale += sorted(set(work_dir.glob('round_*.jsonl')) | set(work_dir.glob('*.labels.jsonl'))
                        | set(work_dir.glob(ANSWERS)))
    if not stale:
        return
    if not overwrite:
        raise FileExistsError(f'{len(stale)} files from an earlier run exist (e.g. {stale[0]}); use a new '
                              'directory, pass resume=True (--resume) to continue that run, or overwrite=True '
                              '(--overwrite) to delete it')
    for f in stale:
        f.unlink()


def make_report(rows: list[dict], tags: dict, runs: dict, result: dict, quotas: dict, bad: list[str],
                count: Counter_, counter_name: str = '') -> dict:
    live = [r for r in rows if not r['excluded']]
    cats: dict[str, dict] = {}
    for sid, t in tags.items():
        c = cats.setdefault(t['category'], {'scenarios': 0, 'scenarios_with_points': 0, 'points': 0, 'actions': {}})
        c['scenarios'] += 1
    with_points: dict[str, set] = defaultdict(set)
    for r in live:
        c = cats[tags[r['session_id']]['category']]
        c['points'] += 1
        a = r['action'].get('action', '?')
        c['actions'][a] = c['actions'].get(a, 0) + 1
        with_points[tags[r['session_id']]['category']].add(r['session_id'])
    for cat, sids in with_points.items():
        cats[cat]['scenarios_with_points'] = len(sids)
    lens = [count(r['stream_text']) for r in live]
    n = len(live)
    reasons: Counter = Counter()
    for run in runs.values():
        reasons.update(run.dropped)
    reasons.update(d['reason'] for d in result['dropped_points'])
    per_session = Counter(r['session_id'] for r in rows)
    for c in cats.values():
        c['asked'] = c['unselected'] = 0
    for r in rows:
        cats[tags[r['session_id']]['category']]['asked'] += 1
    for u in result.get('unselected', ()):
        cats[tags[u['session_id']]['category']]['unselected'] += 1
    idle = sum(r['action'].get('action') == 'idle' for r in live)
    return {
        'followups': sum(r['trigger'] == 'followup' for r in live),
        'multi_span_labels': sum(len(mark_spans(r['action'])) >= 2 for r in live),
        'non_mark_non_idle': sum(r['action'].get('action') not in ('idle', 'mark') for r in live),
        'n_points': len(rows), 'asked': len(rows), 'unselected': len(result.get('unselected', ())),
        'n_interaction': n, 'excluded': len(rows) - n,
        'quotas': quotas, 'by_category': cats,
        'by_action': dict(Counter(r['action'].get('action', '?') for r in live)),
        'by_trigger': dict(Counter(r['trigger'] for r in live)),
        'token_lengths': {**_stats(lens), 'counter': counter_name},
        'dropped_reasons': dict(reasons),
        'points_per_session': {sid: per_session.get(sid, 0) for sid in tags},
        'idle_share': round(idle / n, 4) if n else 0.0,
        'long_doc_share': round(sum(x > LONG_DOC_TOKENS for x in lens) / n, 4) if n else 0.0,
        'unfinished_sessions': result['unfinished'], 'scenario_import_problems': bad,
        'labeling': {k: result[k] for k in ('rounds', 'accepted', 'invalid', 'failed_checks', 'unknown', 'dropped')},
    }


def assert_coverage(report: dict, tags: dict | None = None) -> list[str]:
    """Failures (empty list when fine). `report` is `make_report`'s shape; `tags` (session -> tag) only
    supplies per-category scenario counts when the report lacks them."""
    fails: list[str] = []
    cats = report.get('by_category', {})
    quotas = report.get('quotas') or COVERAGE
    tag_counts = Counter(t['category'] for t in (tags or {}).values())
    for cat, quota in quotas.items():
        got = cats.get(cat, {}).get('scenarios_with_points', 0)
        if got < COVERAGE_MIN_SHARE * quota:
            have = cats.get(cat, {}).get('scenarios', tag_counts.get(cat, 0))
            fails.append(f'{cat}: {got} scenarios produced points, under {COVERAGE_MIN_SHARE:.0%} of quota {quota} '
                         f'({have} scenarios present)')
    lookup = Counter()
    for cat, c in cats.items():
        if cat.startswith('lookup_'):
            lookup.update(c.get('actions', {}))
    for a in ('integrate', 'skip', 'delegate'):
        if lookup[a] == 0:
            fails.append(f'no lookup_* category produced any {a} point')
    for cat in ('quoted_instruction', 'instruction_withdrawn'):
        c = cats.get(cat)
        if c and c.get('points') and not c.get('actions', {}).get('idle'):
            fails.append(f'{cat}: no point has gold idle')
    n = report.get('n_interaction') or 0
    non_idle = sum(v for a, v in report.get('by_action', {}).items() if a != 'idle')
    non_mark = report.get('non_mark_non_idle', 0)
    if non_idle and non_mark < NON_MARK_MIN_SHARE * non_idle:
        fails.append(f'non-mark actions are {non_mark} of {non_idle} non-idle points, under {NON_MARK_MIN_SHARE:.0%}')
    if not non_idle:
        fails.append('no non-idle points')
    followups = report.get('followups', 0)
    if not n or followups < FOLLOWUP_MIN_SHARE * n:
        fails.append(f'follow-up points are {followups} of {n} points, under {FOLLOWUP_MIN_SHARE:.0%}')
    if report.get('multi_span_labels', 0) < 1:
        fails.append('no multi-span mark label')
    idle = report.get('idle_share')
    if idle is None or not IDLE_LOW <= idle <= IDLE_HIGH:
        fails.append(f'idle share {idle} outside {IDLE_LOW:.0%}-{IDLE_HIGH:.0%} of interaction points')
    if report.get('long_doc_share', 0) > LONG_DOC_SHARE + 1e-9:
        fails.append(f'long documents {report.get("long_doc_share")} above the cap {LONG_DOC_SHARE}')
    return fails


# ---------- dedupe ----------

_WS = re.compile(r'\s+')


def _norm(text: str) -> str:
    return _WS.sub(' ', text.lower()).strip()


def _shingles(text: str, k: int) -> set[str]:
    w = text.split()
    if len(w) <= k:
        return {' '.join(w)}
    return {' '.join(w[i:i + k]) for i in range(len(w) - k + 1)}


def _sid(row: dict) -> str:
    return row.get('session_id') or str(row['point_id']).rsplit(':', 1)[0]


def _session_texts(rows: list[dict]) -> dict[str, str]:
    """Longest normalised `<current_text>` per session (the final text, as text only grows)."""
    best: dict[str, str] = {}
    for r in rows:
        t = _norm(current_text_of(r['stream_text']))
        sid = _sid(r)
        if len(t) >= len(best.get(sid, '')):
            best[sid] = t
    return best


def dedupe_against_eval(train_rows: list[dict], eval_rows: list[dict], jaccard: float = 0.6,
                        shingle: int = 8) -> tuple[list[dict], list[str]]:
    """Drop every training session whose text equals, or has shingle Jaccard >= `jaccard` with, an eval
    session text. Returns (kept rows, removed session ids): a session is kept or removed whole."""
    ev_texts = set(_session_texts(eval_rows).values()) - {''}
    ev_sh = [_shingles(t, shingle) for t in ev_texts]
    index: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(ev_sh):
        for sh in s:
            index[sh].append(i)
    removed: list[str] = []
    for sid, text in _session_texts(train_rows).items():
        if not text:
            continue
        if text in ev_texts:
            removed.append(sid)
            continue
        sh = _shingles(text, shingle)
        cand = {i for s in sh for i in index.get(s, ())}
        if any(len(sh & ev_sh[i]) / len(sh | ev_sh[i]) >= jaccard for i in cand):
            removed.append(sid)
    gone = set(removed)
    return [r for r in train_rows if _sid(r) not in gone], sorted(gone)


# ---------- build_sft ----------

def default_general_loader(n: int, seed: int) -> list[dict]:
    """`HuggingFaceH4/no_robots` chat rows (lazy import; downloads on first use, never called by tests)."""
    from datasets import load_dataset
    ds = load_dataset(NO_ROBOTS, split='train').shuffle(seed=seed)
    return [{'messages': [{'role': m['role'], 'content': m['content']} for m in row['messages']]}
            for row in ds.select(range(min(n, len(ds))))]


def _action_name(row: dict) -> str:
    return _gold(row).get('action', '?')


def _gold(row: dict) -> dict:
    """The row's gold action in canonical form (`canonical_action`: canonical keys and order; a mark is v2
    `spans`, so a legacy `span` gold becomes a one-item list)."""
    return canonical_action(row['gold'] if isinstance(row.get('gold'), dict) else row['action'], 'v3')


# Old (v2-labelled) categories whose streams can hold no request or lookup, so their idle/mark labels mean
# the same under v3; `reuse_rows` takes replay rows from these only.
REUSE_CATEGORIES = frozenset({
    'mark_entity_date', 'mark_entity_name', 'mark_entity_amount', 'mark_entity_place', 'mark_entity_time',
    'mark_open_noun', 'mark_literal_words', 'mark_filler', 'mark_hedge', 'mark_sweep_missed',
    'mark_lookalike_negative', 'mark_multi_target_pause', 'mark_leftover_followup', 'quoted_instruction',
    'instruction_withdrawn', 'incomplete_entity_negative', 'idle_plain_prose', 'idle_long_document', 'paste_document'})
_NON_MARK_LINE = re.compile(r'<assistant_action after=\d+>\{"action": "(?!mark")')


def reuse_rows(points_path: Path, tags_path: Path, n: int, seed: int = 0) -> list[dict]:
    """Up to `n` replay rows from an old (v2-labelled) run: train split, a category in REUSE_CATEGORIES, gold idle
    or mark, no tool event and no non-mark prior action in the stream, reviewed or unreviewed but never excluded
    or rejected. Every eligible mark first, then idle, each in a seeded hash order."""
    tags = json.loads(Path(tags_path).read_text())
    ok = []
    for r in read_points(points_path):
        t = tags.get(_sid(r), {})
        if (t.get('category') not in REUSE_CATEGORIES or t.get('split') == 'eval' or r.get('excluded')
                or r.get('review') in NOT_TRAINED or r.get('rules_hash') != V2_RULES_HASH):
            continue
        if r['action'].get('action') not in ('idle', 'mark') or 'source=tool' in r['stream_text'] \
                or _NON_MARK_LINE.search(r['stream_text']):
            continue
        if estimate_tokens(r['stream_text']) + PROMPT_OVERHEAD_TOKENS + 1 > PROMPT_CAP_TOKENS:
            continue  # fitted under the smaller v2 prompt; too long once wrapped in v3
        ok.append(r)
    marks = sorted((r for r in ok if r['action']['action'] == 'mark'), key=lambda r: _hash_key(seed, _pid_of(r)))
    idles = sorted((r for r in ok if r['action']['action'] == 'idle'), key=lambda r: _hash_key(seed, _pid_of(r)))
    return (marks + idles)[:n]


def _pid_of(r: dict) -> str:
    return r.get('point_id') or f"{r['session_id']}:{r['index']}"


def keep_new_idle(row: dict, tag: dict) -> bool:
    """A new (v3) idle trains only when it teaches a contrast: a follow-up, a hold, or any idle of a
    not-for-me session."""
    from .grid import NOT_FOR_ME
    return (row.get('trigger') == 'followup' or is_hold(row['stream_text'], row['action'])
            or (tag.get('factors') or {}).get('group') in NOT_FOR_ME)


NOT_TRAINED = ('fix_rejected', 'conflict')  # review verdicts whose points never train (review.py)


def _load_rows(path: Path, fp: str) -> tuple[list[dict], list[dict], int, int, int]:
    """(kept rows, all rows, excluded, fix_rejected and conflict counts); the fingerprint is checked on all rows."""
    rows = read_points(path) if path else []
    for r in rows:
        if r.get('contract_fingerprint') != fp:
            raise ValueError(f'{path}: point {r.get("point_id")!r} has contract_fingerprint '
                             f'{r.get("contract_fingerprint")!r}, not the current {fp!r}; rebuild the data')
    excluded = sum(bool(r.get('excluded')) for r in rows)
    rejected = sum((not r.get('excluded')) and r.get('review') == 'fix_rejected' for r in rows)
    conflict = sum((not r.get('excluded')) and r.get('review') == 'conflict' for r in rows)
    keep = [r for r in rows if not r.get('excluded') and r.get('review') not in NOT_TRAINED]
    return keep, rows, excluded, rejected, conflict


def _chat(row: dict, kind: str, tag: str, version: str = 'v3', **extra) -> dict:
    return {'id': row['point_id'], 'kind': kind, 'tag': tag,
            'messages': build_messages(row['stream_text'], version) + [{'role': 'assistant', 'content': format_action(_gold(row))}],
            'rules_hash': row.get('rules_hash'), **extra}


def _check_rules(rows: list[dict], allow_mixed: bool) -> dict:
    """Rows per `rules_hash` ('none' for a row without one); raises unless one hash covers every row."""
    counts = dict(Counter(str(r['rules_hash']) if r.get('rules_hash') else 'none' for r in rows))
    if (len(counts) > 1 or 'none' in counts) and not allow_mixed:
        raise ValueError(f'rows were labelled under different or unknown teacher rules (rules_hash counts: {counts}); '
                         'relabel them, or pass allow_mixed_rules=True (--allow-mixed-rules) to build anyway')
    return counts


def _eval_row(row: dict) -> dict:
    """A synthetic held-out point in run_eval's eval-row shape."""
    gold = _gold(row)
    return {'point_id': row['point_id'], 'session_id': _sid(row), 'stream_text': row['stream_text'], 'gold': gold,
            'condition': condition_of(row.get('trigger', ''), row['stream_text'], gold, session_kind='synthetic'),
            'contract_fingerprint': row.get('contract_fingerprint'), 'rules_hash': row.get('rules_hash')}


def _trim_idle(rows: list[dict], seed: int) -> list[dict]:
    """Downsample idle towards half of the points. Follow-up idles (`trigger == 'followup'`, they teach
    "stop after the sweep") are never trimmed but count in the idle share and towards the target."""
    idle = [r for r in rows if _action_name(r) == 'idle']
    non = len(rows) - len(idle)
    if non == 0 or len(idle) / len(rows) <= IDLE_TRIGGER_SHARE:
        return rows
    kept = [r for r in idle if r.get('trigger') == 'followup']
    trimmable = sorted((r for r in idle if r.get('trigger') != 'followup'), key=lambda r: _hash_key(seed, r['point_id']))
    keep = {r['point_id'] for r in kept + trimmable[:max(0, non - len(kept))]}
    return [r for r in rows if _action_name(r) != 'idle' or r['point_id'] in keep]


def _trim_long(rows: list[dict], cap: float, seed: int, count: Counter_) -> list[dict]:
    long_ = [r for r in rows if count(r['stream_text']) > LONG_DOC_TOKENS]
    if not long_:
        return rows
    short = len(rows) - len(long_)
    allowed = int(cap * short / (1 - cap)) if cap < 1 else len(long_)
    if len(long_) <= allowed:
        return rows
    keep = {r['point_id'] for r in sorted(long_, key=lambda r: _hash_key(seed, r['point_id']))[:allowed]}
    return [r for r in rows if count(r['stream_text']) <= LONG_DOC_TOKENS or r['point_id'] in keep]


def build_sft(points_reviewed: Path, eval_reviewed: Path | None, out_train: Path, out_eval: Path,
              ratio: float = 2.0, long_doc_cap: float = 0.15, seed: int = 0,
              general_loader: Callable[[int, int], list[dict]] | None = None, *, tags_path: Path,
              token_counter: Counter_ | None = None,
              out_eval_rows: Path | None = None, allow_mixed_rules: bool = False,
              reuse_points: Path | None = None, reuse_tags: Path | None = None, reuse_n: int = 600,
              general_n: int | None = None) -> dict:
    """Chat-format train/eval files under the v3 prompt. `reuse_points`/`reuse_tags` add up to `reuse_n` replay
    rows from an old run (`reuse_rows`); `general_n` fixes the general row count (else `len(train)/ratio`).
    New v3 grid idles train only when `keep_new_idle`; other rows keep the old idle trim."""
    if (reuse_points is None) != (reuse_tags is None):
        raise ValueError('pass reuse_points and reuse_tags together')
    fp = contract_fingerprint('v3')
    count = token_counter or estimate_tokens
    rows, all_rows, dropped_excluded, dropped_rejected, dropped_conflict = _load_rows(points_reviewed, fp)
    real_eval, real_eval_all, *_ = _load_rows(eval_reviewed, fp) if eval_reviewed else ([], [], 0, 0, 0)
    rules_hashes = _check_rules(all_rows + real_eval_all, allow_mixed_rules)
    tags = json.loads(Path(tags_path).read_text())
    missing = sorted({_sid(r) for r in rows if _sid(r) not in tags})
    if missing:
        raise ValueError(f'{len(missing)} sessions have no entry in {tags_path} (e.g. {missing[:3]}); '
                         'held-out eval scenarios could leak into training')
    tag_of = lambda r: tags.get(_sid(r), {}).get('category', '')  # noqa: E731
    synth_eval = [r for r in rows if tags.get(_sid(r), {}).get('split') == 'eval']
    train_pool = [r for r in rows if tags.get(_sid(r), {}).get('split') != 'eval']

    train_pool, removed = dedupe_against_eval(train_pool, real_eval_all + synth_eval)
    removed_points = len(rows) - len(synth_eval) - len(train_pool)
    is_grid = lambda r: bool((tags.get(_sid(r), {}).get('factors') or {}).get('group'))  # noqa: E731
    grid_rows = [r for r in train_pool if is_grid(r)
                 and (_action_name(r) != 'idle' or keep_new_idle(r, tags.get(_sid(r), {})))]
    train_pool = [r for r in train_pool if not is_grid(r)]
    for _ in range(5):  # trims only remove, so this settles in a pass or two
        before = len(train_pool)
        train_pool = _trim_long(_trim_idle(train_pool, seed), long_doc_cap, seed, count)
        if len(train_pool) == before:
            break
    train_pool = grid_rows + train_pool
    reused = reuse_rows(reuse_points, reuse_tags, reuse_n, seed) if reuse_points else []
    if reused:  # old train sessions must not near-duplicate an eval session either
        for r in reused:
            r.setdefault('point_id', _pid_of(r))
        reused, _ = dedupe_against_eval(reused, real_eval_all + synth_eval)
    if reuse_points:
        reuse_tag_map = json.loads(Path(reuse_tags).read_text())
        for r in reused:
            r.setdefault('point_id', _pid_of(r))

    general = []
    n_general = general_n if general_n is not None else round((len(train_pool) + len(reused)) / ratio)
    if n_general:
        general = list((general_loader or default_general_loader)(n_general, seed))[:n_general]
    shortfall = n_general - len(general)
    if shortfall:
        print(f'WARNING: general data short by {shortfall} rows ({len(general)} of {n_general})', file=sys.stderr)
    out = [_chat(r, 'interaction', tag_of(r)) for r in train_pool]
    out += [_chat(r, 'interaction', 'reuse:' + reuse_tag_map.get(_sid(r), {}).get('category', '')) for r in reused]
    out += [{'id': f'general_{i}', 'kind': 'general', 'tag': '', 'messages': g['messages']}
            for i, g in enumerate(general)]
    random.Random(seed).shuffle(out)

    ev_out = [_chat(r, 'interaction_eval', '', gold=_gold(r), session_kind='real') for r in real_eval]
    ev_out += [_chat(r, 'interaction_eval', tag_of(r), gold=_gold(r), session_kind='synthetic') for r in synth_eval]
    outputs = [(out_train, out), (out_eval, ev_out)]
    if out_eval_rows is not None:
        outputs.append((out_eval_rows, [_eval_row(r) for r in synth_eval]))
    for path, data in outputs:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in data), encoding='utf-8')

    tokens = sum(count(r['stream_text']) + estimate_tokens(format_action(_gold(r))) + PROMPT_OVERHEAD_TOKENS
                 for r in train_pool)
    tokens += sum(estimate_tokens(''.join(m['content'] for m in g['messages'])) for g in general)
    n = len(train_pool)
    per_action = dict(Counter(_action_name(r) for r in train_pool))
    idle_share = per_action.get('idle', 0) / n if n else 0.0
    warnings = []
    if eval_reviewed is None:
        warnings.append('no real-trace eval given, dedupe skipped')
        print('WARNING: no real-trace eval given, dedupe skipped', file=sys.stderr)
    if not n:
        warnings.append('no interaction points left to train on')
    elif not IDLE_LOW <= idle_share <= IDLE_HIGH:
        warnings.append(f'idle share {idle_share:.2f} outside {IDLE_LOW:.0%}-{IDLE_HIGH:.0%} of interaction points')
    return {
        'tokens': tokens, 'est_train_cost_usd': tokens * EPOCHS * TRAIN_USD_PER_MTOK / 1e6,
        'per_action_counts': per_action, 'n_interaction': n, 'n_general': len(general),
        'removed_by_dedupe': removed_points, 'removed_sessions': removed,
        'dropped_fix_rejected': dropped_rejected, 'dropped_conflict': dropped_conflict,
        'dropped_excluded': dropped_excluded,
        'long_doc_share': sum(count(r['stream_text']) > LONG_DOC_TOKENS for r in train_pool) / n if n else 0.0,
        'idle_share': idle_share, 'general_shortfall': shortfall, 'warnings': warnings,
        'n_eval_real': len(real_eval), 'n_eval_synthetic': len(synth_eval),
        'rules_hash': next(iter(rules_hashes)) if len(rules_hashes) == 1 and 'none' not in rules_hashes else None,
        'rules_hashes': rules_hashes,
        'n_reused': len(reused), 'reused_per_action': dict(Counter(_action_name(r) for r in reused)),
        'n_grid': len(grid_rows), 'grid_per_action': dict(Counter(_action_name(r) for r in grid_rows)),
        'grid_holds': sum(is_hold(r['stream_text'], r['action']) for r in grid_rows),
    }


# ---------- CLI ----------

def step_hook(round_file: Path) -> Path | None:
    """Step mode: the round's labels if they exist, else None (generate returns None; rerun with --resume)."""
    labels = round_file.with_suffix('.labels.jsonl')
    return labels if labels.exists() else None


def _file_hook(poll_s: float = 2.0) -> Callable[[Path], Path]:
    """Wait for a labeler (a Claude subagent) to write `<round file>.labels.jsonl`. No API, no spend."""
    def hook(round_file: Path) -> Path:
        labels = round_file.with_suffix('.labels.jsonl')
        print(f'round ready: {round_file}\n  write labels to: {labels}', flush=True)
        while not labels.exists():
            time.sleep(poll_s)
        time.sleep(0.5)
        return labels
    return hook


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m app.synth.build')
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate', help='simulate and label scenarios (file rounds, no spend)')
    g.add_argument('--scenarios', type=Path, required=True)
    g.add_argument('--out-dir', type=Path, required=True)
    g.add_argument('--work-dir', type=Path)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--overwrite', action='store_true', help='delete a previous run\'s outputs and round files first')
    g.add_argument('--resume', action='store_true',
                   help='continue an interrupted run in the same directories (logged answers replay locally)')
    g.add_argument('--pilot', action='store_true', help='use the unscaled COVERAGE quotas')
    g.add_argument('--scale', type=float, default=1.0)
    g.add_argument('--profile', choices=('calibrated', 'default'), default='calibrated',
                   help='typing profile: calibrated from data/synth/traces (default profile when none), or the default')
    g.add_argument('--eval-fraction', type=float, default=0.15,
                   help='share of scenarios held out as the synthetic eval when none is marked eval (0 disables)')
    g.add_argument('--max-items', type=int, default=40,
                   help='most points per labeling round (one per session at a time); raise it for big runs')
    g.add_argument('--ask-rates', help='JSON object of AskRates fields, e.g. \'{"chunk": 0.1, "cap": 30}\'')
    g.add_argument('--step', action='store_true',
                   help='write one labeling round and exit; rerun with --resume after its labels exist')
    g.add_argument('--ask-mode', choices=('rates', 'window', 'boundary'), default='rates',
                   help='window: ask only request, result and pause moments (v3 grid runs); '
                        'boundary: ask every clause/sentence end and pause, the rest idle (v4 reaction runs)')
    g.add_argument('--version', choices=('v3', 'v4'), default='v3', help='prompt version of the labels')
    s = sub.add_parser('sft', help='build the chat-format train and eval jsonl')
    s.add_argument('--points', type=Path, required=True, help='reviewed points jsonl (review.ingest_review output)')
    s.add_argument('--eval', type=Path, help='reviewed real-trace eval jsonl')
    s.add_argument('--out-train', type=Path, required=True)
    s.add_argument('--out-eval', type=Path, required=True)
    s.add_argument('--out-eval-rows', type=Path, help='also write the synthetic eval split as run_eval rows')
    s.add_argument('--tags', type=Path, required=True, help='scenario_tags.json from generate')
    s.add_argument('--ratio', type=float, default=2.0)
    s.add_argument('--long-doc-cap', type=float, default=0.15)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--reuse-points', type=Path, help='an old run\'s points: add idle/mark replay rows')
    s.add_argument('--reuse-tags', type=Path, help='that run\'s scenario_tags.json')
    s.add_argument('--reuse-n', type=int, default=600)
    s.add_argument('--general-n', type=int, help='general rows (default: interaction rows / --ratio)')
    s.add_argument('--allow-mixed-rules', action='store_true',
                   help='build from rows labelled under different (or unknown) teacher rules')
    a = ap.parse_args(argv)
    if a.cmd == 'generate':
        rates = None
        if a.ask_rates:
            try:
                rates = AskRates(**json.loads(a.ask_rates))
            except (json.JSONDecodeError, TypeError) as exc:
                ap.error(f'--ask-rates: {exc}; valid keys: {", ".join(AskRates.__dataclass_fields__)}')
        p = generate(a.pilot, a.seed, a.out_dir, a.scenarios, step_hook if a.step else _file_hook(), a.work_dir, scale=a.scale,
                     overwrite=a.overwrite, ask_rates=rates, resume=a.resume, eval_fraction=a.eval_fraction,
                     profile=DEFAULT_PROFILE if a.profile == 'default' else None, max_items=a.max_items,
                     ask_mode=a.ask_mode, version=a.version)
        if p is None:
            return 0
        report = json.loads((p.parent / 'report.json').read_text())
        fails = assert_coverage(report, json.loads((p.parent / 'scenario_tags.json').read_text()))
        print(f'wrote {p}: {report["n_points"]} points; coverage failures: {len(fails)}')
        for f in fails:
            print('  -', f)
        return 0
    counter = real_stream_counter()
    res = build_sft(a.points, a.eval, a.out_train, a.out_eval, a.ratio, a.long_doc_cap, a.seed,
                    tags_path=a.tags, token_counter=counter, out_eval_rows=a.out_eval_rows, allow_mixed_rules=a.allow_mixed_rules,
                    reuse_points=a.reuse_points, reuse_tags=a.reuse_tags, reuse_n=a.reuse_n, general_n=a.general_n)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
