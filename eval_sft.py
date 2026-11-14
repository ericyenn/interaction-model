"""Evaluate a model's action choices on held-out decision points.

Compare base vs fine-tuned:
    python eval_sft.py --base                       # base model, no adapter
    python eval_sft.py --log_path runs/sft     # final SFT checkpoint
    python eval_sft.py --eval data/sft_eval_hard.jsonl   # hard set (see gen_streams.py --hard)

Reports parse rate, action-type accuracy, a confusion matrix (gold rows x predicted cols),
and argument matches for mark spans / integrate sources.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import tinker
from tinker_cookbook import checkpoint_utils

from schema import ACTIONS, SYSTEM_PROMPT, format_action
from tinker_utils import get_renderer, sample_actions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/sft_eval.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--log_path", default="runs/sft")
    ap.add_argument("--model_path", default=None, help="tinker://... sampler path (overrides --log_path)")
    ap.add_argument("--base", action="store_true", help="evaluate the base model instead")
    ap.add_argument("--show", type=int, default=8, help="print this many errors")
    args = ap.parse_args()

    examples = [json.loads(line) for line in open(args.eval)]
    service = tinker.ServiceClient()
    if args.base:
        client, label = service.create_sampling_client(base_model=args.model).result(), "base"
    else:
        path = args.model_path
        if path is None:
            rec = checkpoint_utils.get_last_checkpoint(args.log_path, required_key="sampler_path")
            assert rec is not None, f"no sampler checkpoint in {args.log_path}/checkpoints.jsonl"
            path = rec.sampler_path
        client, label = service.create_sampling_client(model_path=path).result(), path
    print(f"evaluating {label} on {len(examples)} decision points")

    renderer = get_renderer(args.model)
    prompts = [ex["messages"][1]["content"] for ex in examples]
    outputs = sample_actions(client, renderer, prompts, SYSTEM_PROMPT)

    confusion: dict[str, Counter] = defaultdict(Counter)
    by_tag: dict[str, list[bool]] = defaultdict(list)
    n_parsed = n_correct = n_arg = n_arg_ok = 0
    errors, results = [], []
    for ex, (raw, pred) in zip(examples, outputs):
        gold = json.loads(ex["messages"][-1]["content"])
        p = pred["action"] if pred else "UNPARSEABLE"
        confusion[gold["action"]][p] += 1
        ok = p == gold["action"]
        n_parsed += pred is not None
        n_correct += ok
        by_tag[ex["tag"]].append(ok)
        if ok and gold["action"] in ("mark", "integrate"):
            key = "span" if gold["action"] == "mark" else "source"
            n_arg += 1
            n_arg_ok += pred.get(key) == gold.get(key)
        if not ok:
            errors.append((ex, gold, raw))
        results.append({"id": ex["id"], "tag": ex["tag"], "gold": gold, "pred": pred, "raw": raw})

    n = len(examples)
    print(f"\nparse rate:      {n_parsed}/{n} = {n_parsed / n:.0%}")
    print(f"action accuracy: {n_correct}/{n} = {n_correct / n:.0%}")
    if n_arg:
        print(f"arg match (mark span / integrate source, when action correct): {n_arg_ok}/{n_arg}")

    cols = [*ACTIONS, "UNPARSEABLE"]
    print("\nconfusion (rows=gold, cols=pred)")
    print(f"{'':>11}" + "".join(f"{c[:6]:>8}" for c in cols))
    for g in ACTIONS:
        if confusion[g]:
            print(f"{g:>11}" + "".join(f"{confusion[g][c]:>8}" for c in cols))

    print("\naccuracy by tag")
    for tag, oks in sorted(by_tag.items()):
        print(f"  {tag:<20} {sum(oks)}/{len(oks)}")

    for ex, gold, raw in errors[: args.show]:
        print("\n" + "-" * 80)
        print(f"{ex['id']} tag={ex['tag']}")
        print("\n".join(ex["messages"][1]["content"].splitlines()[-10:]))
        print("gold:", format_action(gold))
        print("pred:", raw)

    suffix = Path(args.eval).stem.replace("sft_eval", "")  # "" for normal, "_hard" for hard
    out = Path(args.log_path) / f"eval_{'base' if args.base else 'sft'}{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
