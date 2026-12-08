"""On-policy rollouts: the trained checkpoint acts in the typing simulator, as it would in the live app.

A request that fails (a timeout, the transport's billing latch) stops the run before its round is recorded, so
a resumed run asks that round again; only a completion that does not parse counts as the model's (non-)answer.

Every simulated decision point is asked (`ask_mode='all'`); each labeling round goes to the model at once,
up to `concurrency` points in flight. The model's action becomes the stream's history, so later points see
what this model actually did. Actions the simulator cannot execute (a malformed action, a speak about a
result that has not arrived) are logged and continue the session as idle, as the live app drops them.

Writes `<out>/points.jsonl` (stream + the model's executed action per point) and `<out>/rollout_log.jsonl`
(per point: the raw action, whether it was executed, problems, action-name probabilities). Paid: Tinker sampling.

  cd backend && uv run python -m app.synth.dpo.rollout --scenarios ../data/synth/dpo/scenarios_dpo.jsonl \\
      --out ../data/synth/dpo/rollout --sampler tinker://... --concurrency 96
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path

from ..checks import check_point
from ..run_eval import predict

VERSION = 'v4'


def stream_key(stream_text: str) -> str:
    return hashlib.sha256(stream_text.encode()).hexdigest()[:20]


async def _predict_rows(transport, rows: list[dict], concurrency: int) -> list[tuple[dict | None, str]]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(r):
        async with sem:
            try:
                return await predict(transport, r['stream_text'], VERSION), ''
            except Exception as exc:  # reported by the hook, which stops the run
                return None, f'{type(exc).__name__}: {exc}'[:200]
    return await asyncio.gather(*(one(r) for r in rows))


def policy_hook(transport, log_path: Path, concurrency: int = 32, loop: asyncio.AbstractEventLoop | None = None):
    """`labeler_hook(round_file) -> labels_file` that answers every row of a round with the model's action."""
    loop = loop or asyncio.new_event_loop()
    log_path = Path(log_path)

    def hook(round_file: Path) -> Path:
        import time
        rows = [json.loads(l) for l in Path(round_file).read_text().splitlines() if l.strip()]
        t0 = time.monotonic()
        preds = loop.run_until_complete(_predict_rows(transport, rows, concurrency))
        errors = [e for _, e in preds if e]
        if errors:  # a failed request (a timeout, a billing latch) is not the model's answer: stop, unrecorded
            raise SystemExit(f'{Path(round_file).name}: {len(errors)} of {len(rows)} requests failed ({errors[0]}); '
                             'nothing from this round was recorded. Run the same command again with RESUME=1 '
                             '(--resume) to continue from here with a fresh connection.')
        print(f'{Path(round_file).name}: {len(rows)} decisions in {time.monotonic() - t0:.0f}s, '
              f'{sum(1 for a, _ in preds if a and a.get("action") != "idle")} acted', flush=True)
        labels, logs = [], []
        for r, (action, error) in zip(rows, preds):
            problems = [error] if error else (['no action'] if action is None
                                              else check_point(r['stream_text'], action, VERSION, rules='dpo'))
            executed = action if action is not None and not problems else {'action': 'idle'}
            labels.append({'point_id': r['point_id'], 'action': executed})
            logs.append({'key': stream_key(r['stream_text']), 'raw': action, 'executed': not problems,
                         'problems': problems, 'probs': getattr(transport, 'last_probs', {}).get(r['stream_text'])})
        out = Path(round_file).with_suffix('.labels.jsonl')
        out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in labels))
        with log_path.open('a') as f:
            f.write(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in logs))
        return out
    return hook


class ProbsTransport:
    """Wraps a transport and remembers each stream's action-name probabilities (for review and analysis)."""
    def __init__(self, inner):
        self.inner, self.last_probs, self._by_prefix = inner, {}, {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def prefix(self, stream_text):
        p = self.inner.prefix(stream_text)
        self._by_prefix[id(p)] = stream_text
        return p

    async def score_names(self, prefix):
        from ...contracts import ACTIONS
        scores = await self.inner.score_names(prefix)
        stream = self._by_prefix.pop(id(prefix), None)
        if stream is not None:
            z = max(scores)
            ex = [math.exp(s - z) for s in scores]
            self.last_probs[stream] = {a: round(e / sum(ex), 4) for a, e in zip(ACTIONS, ex)}
        return scores


def main(argv: list[str] | None = None, transport=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenarios', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sampler', default='', help='tinker:// sampler path of the checkpoint to roll out')
    ap.add_argument('--concurrency', type=int, default=96, help='points predicted at once')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--budget', type=float, default=500.0, help='USD cap for this run\'s sampling ledger')
    ap.add_argument('--resume', action='store_true', help='continue a stopped run from its logged answers')
    a = ap.parse_args(argv)
    from ..build import generate
    if transport is None:
        from dotenv import load_dotenv
        from ..run_eval import ROOT, make_transport
        load_dotenv(ROOT / '.env')
        if not a.sampler:
            raise SystemExit('give --sampler (the checkpoint to roll out)')
        transport = make_transport(a.sampler, a.budget)
        transport.prompt_version = VERSION
        loop = asyncio.new_event_loop()
        loop.run_until_complete(asyncio.wait_for(transport.prepare(), timeout=getattr(transport, 'prepare_timeout_s', 90)))
    else:
        loop = asyncio.new_event_loop()
    probs = ProbsTransport(transport)
    a.out.mkdir(parents=True, exist_ok=True)
    hook = policy_hook(probs, a.out / 'rollout_log.jsonl', a.concurrency, loop)
    generate(pilot=False, seed=a.seed, out_dir=a.out, scenarios_path=a.scenarios, labeler_hook=hook,
             max_items=100_000, ask_mode='all', version=VERSION, rules='dpo', resume=a.resume, eval_fraction=0)
    log = [json.loads(l) for l in (a.out / 'rollout_log.jsonl').read_text().splitlines() if l.strip()]
    acted = sum(1 for x in log if x['raw'] and x['raw'].get('action') != 'idle')
    print(f'rollout done: {len(log)} decisions, {acted} non-idle, '
          f'{sum(not x["executed"] for x in log)} not executable; points: {a.out / "points.jsonl"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
