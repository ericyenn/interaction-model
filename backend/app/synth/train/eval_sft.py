"""Reference action-accuracy eval of a Tinker sampler path on `sft_eval.jsonl` rows.

Adapted from the friend's eval_sft.py. The primary eval is `app.synth.run_eval` (the app's own scoring
path); this prints parse rate, action accuracy and a confusion matrix only. tinker is imported inside
`run` so the module imports offline; running it samples on Tinker.

Spend: the estimate (`run_eval.estimate`, one prompt pass plus up to MAX_TOKENS sampled per row) is
printed first; a run over $1 needs `--yes` (`--estimate-only` stops after the estimate); the estimated
cost is recorded in data/synth/spend.json under `tinker:eval-sft-<eval file stem>` before sampling,
so train_sft's Tinker cap counts it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ...schema import ACTIONS, parse_action
from .. import run_eval

ROOT = Path(__file__).resolve().parents[4]
LEDGER_PATH = ROOT / 'data/synth/spend.json'
MAX_TOKENS = 256  # sampled tokens per row (the SamplingParams below)


def score_rows(examples: list[dict], raws: list[str]) -> dict:
    """Pure scoring of raw model outputs against the gold assistant message of each example."""
    confusion: dict[str, Counter] = defaultdict(Counter)
    by_tag: dict[str, list[bool]] = defaultdict(list)
    parsed = correct = 0
    for ex, raw in zip(examples, raws):
        gold = json.loads(ex['messages'][-1]['content'])
        pred = parse_action(raw)
        p = pred['action'] if pred else 'UNPARSEABLE'
        confusion[gold['action']][p] += 1
        parsed += pred is not None
        ok = p == gold['action']
        correct += ok
        by_tag[ex.get('tag', '')].append(ok)
    return {'n': len(examples), 'parsed': parsed, 'correct': correct,
            'confusion': {g: dict(c) for g, c in confusion.items()},
            'by_tag': {t: [sum(v), len(v)] for t, v in by_tag.items()}}


def estimate(examples: list[dict]) -> dict:
    """run_eval's estimate over the prompt text of each row (system prompt counted as overhead)."""
    return run_eval.estimate([{'stream_text': ''.join(m['content'] for m in ex['messages'][:-1] if m['role'] != 'system')}
                              for ex in examples], prompt_passes=1, completion_tokens=MAX_TOKENS)


def run(args, examples: list[dict]) -> list[str]:
    """Sample every example on Tinker; the raw outputs in order."""
    from dotenv import load_dotenv
    load_dotenv()
    import tinker
    from tinker_cookbook import renderers

    from ...trained_policy import get_renderer

    service = tinker.ServiceClient(api_key=os.environ['TINKER_API_KEY'])
    client = service.create_sampling_client(model_path=args.model_path).result()
    renderer = get_renderer(args.model)
    params = tinker.SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, stop=renderer.get_stop_sequences())
    raws = []
    for start in range(0, len(examples), 64):
        futs = [client.sample(prompt=renderer.build_generation_prompt(ex['messages'][:-1]), num_samples=1,
                              sampling_params=params) for ex in examples[start:start + 64]]
        for fut in futs:
            msg, _ = renderer.parse_response(fut.result().sequences[0].tokens)
            raws.append(renderers.get_text_content(msg))
    return raws


def main(argv=None, sample_fn=None) -> int:
    """`sample_fn(args, examples) -> raw outputs` replaces the Tinker sampler (tests)."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/synth/sft_eval.jsonl')
    ap.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B')
    ap.add_argument('--model_path', required=True, help='tinker://... sampler path')
    ap.add_argument('--estimate-only', action='store_true', help='print the estimate and exit')
    ap.add_argument('--yes', action='store_true', help=f'allow a run estimated over ${run_eval.MAX_UNCONFIRMED_USD:.0f}')
    args = ap.parse_args(argv)
    examples = [json.loads(line) for line in open(args.eval) if line.strip()]
    est = estimate(examples)
    run_eval.print_estimate(est)
    if args.estimate_only:
        return 0
    run_eval.check_estimate(est, args.yes)
    run_eval.record_estimated_spend(f'tinker:eval-sft-{Path(args.eval).stem}', est['usd'], LEDGER_PATH)
    res = score_rows(examples, (sample_fn or run)(args, examples))
    n = res['n'] or 1
    print(f"parse rate {res['parsed']}/{res['n']} = {res['parsed'] / n:.0%}; "
          f"action accuracy {res['correct']}/{res['n']} = {res['correct'] / n:.0%}")
    for g in ACTIONS:
        if g in res['confusion']:
            print(f'  gold {g}: {res["confusion"][g]}')
    for tag, (ok, tot) in sorted(res['by_tag'].items()):
        print(f'  {tag:<20} {ok}/{tot}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
