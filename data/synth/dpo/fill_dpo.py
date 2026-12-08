"""Write the reply text of mined speak candidates with the reference model (PAID: Tinker sampling, small).

For each `speak_on_topic` candidate, sft_v41 completes the action from a forced head
`respond", "source": "lookup_N", "text": "` so the chosen reply reads like the model's own; a reply that fails the
checks (ungrounded, too long) falls back to the result's own sentence, which is grounded by construction.

  cd backend && uv run python ../data/synth/dpo/fill_dpo.py [rollout_dir] [--concurrency 64]
      <rollout_dir>/mined.jsonl -> <rollout_dir>/mined_filled.jsonl
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.checks import MAX_REPLY_CHARS, check_point  # noqa: E402
from app.synth.dpo.mine import parse_point  # noqa: E402
from app.schema import parse_action  # noqa: E402

DPO = Path(__file__).resolve().parent
SAMPLER = 'tinker://a3a3bd6a-49bd-5f6f-800e-5bcf19d7cc0f:train:0/sampler_weights/final'


def fallback_text(result: str) -> str:
    first = re.split(r'(?<=[.!?])\s', result.strip())[0]
    return first[:MAX_REPLY_CHARS].rstrip()


async def fill_one(transport, c: dict) -> dict:
    lid = c['chosen']['source']
    head = f'respond", "source": "{lid}", "text": "'
    try:
        text = await transport.complete_from(transport.prefix(c['stream_text']), head)
        action = parse_action(text, 'v4')
    except Exception:
        action = None
    how = 'model'
    if not action or action.get('action') != 'respond' or action.get('source') != lid \
            or check_point(c['stream_text'], action, 'v4', rules='dpo'):
        result = parse_point(c['stream_text']).results[lid][1]
        action = {'action': 'respond', 'source': lid, 'text': fallback_text(result)}
        how = 'fallback'
    return {**c, 'chosen': action, 'fill': how}


async def run(transport, cands: list[dict], concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(c):
        if c['chosen'].get('action') != 'respond' or c['chosen'].get('text'):
            return c
        async with sem:
            return await fill_one(transport, c)
    return await asyncio.gather(*(one(c) for c in cands))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', default=str(DPO / 'rollout'))
    ap.add_argument('--concurrency', type=int, default=64)
    ap.add_argument('--sampler', default=SAMPLER)
    a = ap.parse_args()
    run_dir = Path(a.run)
    cands = [json.loads(l) for l in (run_dir / 'mined.jsonl').read_text().splitlines() if l.strip()]
    from dotenv import load_dotenv
    from app.synth.run_eval import make_transport
    load_dotenv(ROOT / '.env')
    transport = make_transport(a.sampler, 50.0)
    transport.prompt_version = 'v4'
    loop = asyncio.new_event_loop()
    loop.run_until_complete(asyncio.wait_for(transport.prepare(), timeout=90))
    out = loop.run_until_complete(run(transport, cands, a.concurrency))
    (run_dir / 'mined_filled.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in out))
    n = sum(1 for c in out if c.get('fill'))
    print(f'{n} replies written ({sum(1 for c in out if c.get("fill") == "fallback")} from the result sentence); '
          f'{run_dir / "mined_filled.jsonl"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
