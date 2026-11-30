"""Score a Tinker sampler on an eval file with the app's own trained scoring path.

  python -m app.synth.run_eval --eval eval.jsonl --sampler tinker://... --out result.json --prompt-version {v1,v2} [--list] [--max-points N] [--yes] [--concurrency N]

`--prompt-version` is required (also with `--list`): v1 for the friend's checkpoint, v2 for ours.

Result JSON: `predictions`, `scores` (over the points that could be predicted), `failed` (count and
reasons by error class, key-free) and `too_long` (points whose prompt exceeds the cap on the real
tokenizer; counted separately, excluded from every rate denominator, not re-rendered: eval streams are
pre-shrunk with a 4-chars/token estimate, so at the cap eval and live can differ). A failed point is
an unparseable prediction (wrong for its gold action). The run aborts early when the first 5
predictions all fail with one error class, and exits 1 when more than 5% of points fail. The
transport budget is the estimate x 1.5 capped at $5 (with `--yes`: x3, capped at $25), on a
throwaway ledger (data/synth/eval_ledger.sqlite), not the app's playground ledger.

Per stream (the exact prompt the app would send): score the six action names after the prefilled
`{"action": "`, take the argmax, complete the JSON with the name prefilled (idle skips the
completion). This is `TrainedPolicy.decide` minus the editor mapping (`to_action`), over
`TrainedTransport`. `--list` prints the plan and makes no call. Tinker is imported only in a real
run; keys come from `.env` and are never printed. A real run refuses an estimate over $1 without
`--yes`, and records its ESTIMATED cost (an upper bound) in the spend ledger (data/synth/spend.json)
under `tinker:eval-<eval file stem>` before the first call, so train_sft's Tinker cap (which sums every
`tinker:` entry) counts eval spend too.

Prompt version v1 (the friend's checkpoint): the eval streams are stored in the v2 form (one `spans`
line per mark decision); `v1_stream` re-renders every prior mark line as the v1 app does (one
single-`span` line per span, same `after=N`) before scoring, and follow-up points
(`condition.moment == 'followup'`) are excluded, since a v1 app never makes them; the excluded
count is printed and recorded under `excluded_followups`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from pathlib import Path

from ..budget import TRAINED_BASE_MODEL
from ..schema import ACTIONS, PROMPT_VERSIONS, actions_for, mark_spans, parse_action, render_prior_mark
from ..tinker_policy import normalize_scores
from ..trained_policy import PromptTooLong, safe_reason
from .score import score
from .spend import SpendLedger

# USD per 1M tokens for Qwen3.6-35B-A3B on Tinker. Task 9 will formalise PRICES.
TINKER_PRICES = {'prefill': 0.45, 'sample': 1.335}
from .points import PROMPT_OVERHEAD_TOKENS  # system prompt (v3, the largest), chat template and prefill
COMPLETION_TOKENS = 60  # sampled tokens per non-idle completion, upper-side guess
MAX_UNCONFIRMED_USD = 1.0
ROOT = Path(__file__).resolve().parents[3]
LEDGER_PATH = ROOT / 'data/synth/spend.json'  # the same ledger train_sft caps Tinker spend with
ABORT_AFTER = 5  # abort when this many first predictions all fail with one error class
MAX_FAILED_SHARE = 0.05


_ITEM = re.compile(r'(<stream_event [^>\n]*>\n.*?\n</stream_event>)|<assistant_action after=(\d+)>(.*?)</assistant_action>',
                   re.DOTALL)
_CURRENT_OPEN = '\n<current_text>\n'


def v1_stream(stream_text: str) -> str:
    """`stream_text` with every prior mark line (before the final `<current_text>` block) rendered as
    the v1 app renders it: one single-`span` line per span, in v1 key order, keeping `after=N`. Event
    blocks, non-mark lines and the current text are unchanged."""
    cut = stream_text.rfind(_CURRENT_OPEN)
    head, tail = (stream_text[:cut], stream_text[cut:]) if cut >= 0 else (stream_text, '')

    def one(m: re.Match) -> str:
        if m.group(1) is not None:
            return m.group(0)  # an event block: user text in it is never rewritten
        try:
            action = json.loads(m.group(3))
        except json.JSONDecodeError:
            return m.group(0)
        if not mark_spans(action):
            return m.group(0)
        return '\n'.join(f'<assistant_action after={m.group(2)}>{body}</assistant_action>'
                         for body in render_prior_mark(action, 'v1'))
    return _ITEM.sub(one, head) + tail


def estimate(rows: list[dict], prompt_passes: int = 2, completion_tokens: int = COMPLETION_TOKENS) -> dict:
    """Upper-side token and cost estimate. By default every point is scored (prefill) and completed
    (prefill + sample); a plain sampler (eval_sft) passes `prompt_passes=1` and its max tokens."""
    prompt = sum(math.ceil(len(r['stream_text']) / 4) + PROMPT_OVERHEAD_TOKENS for r in rows)
    sampled = completion_tokens * len(rows)
    tokens = prompt_passes * prompt + sampled
    usd = (prompt_passes * prompt * TINKER_PRICES['prefill'] + sampled * TINKER_PRICES['sample']) / 1_000_000
    return {'points': len(rows), 'tokens': tokens, 'usd': usd}


def print_estimate(est: dict) -> None:
    print(f'points: {est["points"]}')
    print(f'estimated tokens: {est["tokens"]:,}')
    print(f'estimated cost: ${est["usd"]:.4f}')


def check_estimate(est: dict, yes: bool) -> None:
    """Refuse (SystemExit) an estimate over MAX_UNCONFIRMED_USD without `--yes`."""
    if est['usd'] > MAX_UNCONFIRMED_USD and not yes:
        raise SystemExit(f'estimate ${est["usd"]:.2f} is over ${MAX_UNCONFIRMED_USD:.0f}; pass --yes to run')


def record_estimated_spend(label: str, usd: float, ledger_path: Path) -> None:
    """Record an estimated Tinker spend under a `tinker:` label before spending; refuses to spend
    (SystemExit) when the ledger cannot be written."""
    from .train.train_sft import TINKER_CAP_USD
    try:
        SpendLedger(ledger_path, TINKER_CAP_USD).record_usd(label, usd, model=TRAINED_BASE_MODEL)
    except Exception as exc:
        raise SystemExit(f'cannot record the estimated spend in {ledger_path} ({type(exc).__name__}); not running')


def budget_usd(est_usd: float, yes: bool) -> float:
    return min(est_usd * 3, 25.0) if yes else min(est_usd * 1.5, 5.0)


def make_transport(sampler: str, budget: float = MAX_UNCONFIRMED_USD):
    """The app's trained transport on a throwaway ledger (lazy: tinker is imported on prepare)."""
    from decimal import Decimal

    from ..store import Store
    from ..trained_policy import TrainedTransport
    os.environ['TINKER_SAMPLER_PATH'] = sampler
    ledger = ROOT / 'data/synth/eval_ledger.sqlite'
    for suffix in ('', '-wal', '-shm'):  # reservations are never settled by the transport: start every run clean
        Path(str(ledger) + suffix).unlink(missing_ok=True)
    store = Store(ledger, limit=Decimal(str(budget)))
    return TrainedTransport(store, max_usd=Decimal(str(budget)))


async def predict(transport, stream_text: str, version: str = 'v2') -> dict | None:
    """The transport scores the six app names; v3 takes the argmax over its five (integrate is ignored)."""
    prefix = transport.prefix(stream_text)
    scores = normalize_scores(await transport.score_names(prefix)).logprobs
    names = [a for a in actions_for(version) if a in scores]  # scored names only (integrate is no longer scored)
    name = max(names, key=lambda a: scores[a])
    if name == 'idle':
        return {'action': 'idle'}
    parsed = parse_action(await transport.complete(prefix, name), version)
    return parsed if parsed is not None and parsed['action'] == name else None


async def run(transport, rows: list[dict], version: str = 'v2', concurrency: int = 1) -> dict:
    """Predictions (in row order) plus `failed` and `too_long` bookkeeping; raises SystemExit on an early abort.

    The first ABORT_AFTER rows run one at a time so a broken setup aborts before more spend; the rest run
    up to `concurrency` at once (each point's requests are unchanged, so results match a sequential run)."""
    await asyncio.wait_for(transport.prepare(), timeout=getattr(transport, 'prepare_timeout_s', 45))
    failed = {'count': 0, 'reasons': {}}

    async def one(r):
        try:
            return r['point_id'], await predict(transport, r['stream_text'], version), None
        except PromptTooLong:
            return r['point_id'], None, 'too_long'
        except Exception as exc:  # a failed point is unparseable, not a crash; the reason is key-free
            return r['point_id'], None, exc

    def book(res):
        pid, action, err = res
        if err == 'too_long':
            return None, None
        cls = None
        if err is not None:
            cls = type(err).__name__
            slot = failed['reasons'].setdefault(cls, {'count': 0, 'reason': safe_reason(err)})
            slot['count'] += 1
            failed['count'] += 1
        elif action is None:
            cls = 'UnparseableAction'
            failed['count'] += 1
            failed['reasons'].setdefault(cls, {'count': 0, 'reason': 'completion not a valid action of the chosen name'})['count'] += 1
        return {'point_id': pid, 'action': action}, cls

    out, too_long, first_classes = [], [], []

    def take(res):
        pred, cls = book(res)
        if pred is None:
            too_long.append(res[0])
            return
        out.append(pred)
        if len(first_classes) < ABORT_AFTER:
            first_classes.append(cls)
            if len(first_classes) == ABORT_AFTER and first_classes[0] and len(set(first_classes)) == 1:
                raise SystemExit(f'aborting: the first {ABORT_AFTER} predictions all failed with {cls}: '
                                 f'{failed["reasons"][cls]["reason"]}')

    i = 0
    while i < len(rows) and len(first_classes) < ABORT_AFTER:
        take(await one(rows[i]))
        i += 1
    sem = asyncio.Semaphore(max(1, concurrency))

    async def gated(r):
        async with sem:
            return await one(r)

    for res in await asyncio.gather(*(gated(r) for r in rows[i:])):
        take(res)
    return {'predictions': out, 'failed': failed, 'too_long': too_long}


def main(argv: list[str] | None = None, transport_factory=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', required=True, type=Path)
    ap.add_argument('--sampler', default='', help='tinker:// path; default env/.env TINKER_SAMPLER_PATH')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--prompt-version', choices=PROMPT_VERSIONS, required=True,
                    help='system prompt scored with (v1: the friend checkpoint; v2: sft_2000; v3: the v3 data)')
    ap.add_argument('--list', action='store_true', help='print the plan and estimate; make no calls')
    ap.add_argument('--max-points', type=int)
    ap.add_argument('--yes', action='store_true', help='allow a run estimated over $1')
    ap.add_argument('--concurrency', type=int, default=8,
                    help='points predicted at once after the first 5 (default 8; 1 = one at a time)')
    ap.add_argument('--backend', choices=('tinker', 'modal'), default='tinker',
                    help='tinker: the --sampler checkpoint; modal: the model served by serving/modal_serve.py (.env MODAL_*)')
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in args.eval.read_text().splitlines() if l.strip()]
    if args.max_points is not None:
        rows = rows[:args.max_points]
    excluded = []
    if args.prompt_version == 'v1':  # a v1 app never makes follow-ups and renders one line per span
        excluded = [r['point_id'] for r in rows if (r.get('condition') or {}).get('moment') == 'followup']
        rows = [{**r, 'stream_text': v1_stream(r['stream_text'])} for r in rows
                if (r.get('condition') or {}).get('moment') != 'followup']
    est = estimate(rows)
    print(f'prompt version: {args.prompt_version}; backend: {args.backend}')
    if excluded:
        print(f'excluded follow-up points: {len(excluded)} (a v1 app never makes them)')
    print_estimate(est)
    if args.list:
        return 0
    if args.backend == 'modal':  # billed as Modal GPU time, not Tinker tokens: no estimate gate, no ledger entry
        if transport_factory is None:
            from dotenv import load_dotenv
            load_dotenv(ROOT / '.env')
            from ..modal_transport import ModalTransport
            transport = ModalTransport(None)
        else:
            transport = transport_factory('modal', 0.0)
    else:
        check_estimate(est, args.yes)
        if transport_factory is None:
            from dotenv import load_dotenv
            load_dotenv(ROOT / '.env')  # the sampler path may live only there; never printed
            sampler = args.sampler or os.getenv('TINKER_SAMPLER_PATH', '')
        else:
            sampler = args.sampler
        if not sampler:
            raise SystemExit('give --sampler or set TINKER_SAMPLER_PATH (in the environment or .env)')
        transport = (transport_factory or make_transport)(sampler, budget_usd(est['usd'], args.yes))
        record_estimated_spend(f'tinker:eval-{args.eval.stem}', est['usd'], LEDGER_PATH)
    transport.prompt_version = args.prompt_version  # TrainedTransport.prefix renders with it
    res = asyncio.run(run(transport, rows, args.prompt_version, args.concurrency))
    skipped = set(res['too_long'])
    scored = [r for r in rows if r['point_id'] not in skipped]
    result = {'eval': str(args.eval), 'prompt_version': args.prompt_version, 'estimate': est,
              'excluded_followups': {'count': len(excluded), 'point_ids': excluded}, 'predictions': res['predictions'],
              'failed': res['failed'], 'too_long': {'count': len(skipped), 'point_ids': res['too_long']},
              'scores': score(scored, res['predictions'])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    o = result['scores']['overall']
    keys = ('mark_recall', 'false_mark_rate', 'mark_precision', 'idle_correctness')
    if args.prompt_version in ('v3', 'v4'):
        keys += ('hold_correctness', 'source_accuracy', 'reply_grounded')
    if args.prompt_version == 'v4':
        keys += ('reaction_recall', 'false_reaction_rate', 'premature_reaction', 'emotion_agreement', 'emotion_acceptable', 'level_agreement')
    for k in keys:
        print(f'{k}: {o[k]["value"]} (n={o[k]["n"]})')
    print(f'failed: {res["failed"]["count"]}, too long: {len(skipped)}')
    if res['failed']['count'] > MAX_FAILED_SHARE * (len(rows) - len(skipped)):
        print(f'more than {MAX_FAILED_SHARE:.0%} of points failed', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
