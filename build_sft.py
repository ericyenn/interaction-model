"""Turn reviewed labels into SFT chat data, mixed with general assistant data.

The post mixes interaction decisions with general assistant data at ~2:1. It doesn't say
which side is bigger; we default to 2 interaction : 1 general (--ratio 2.0) so the model
keeps its general chat ability without drowning out the new behavior.

Usage:
    python build_sft.py --inp data/decisions.jsonl --ratio 2.0
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import datasets

from schema import build_messages, format_action


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/decisions.jsonl")
    ap.add_argument("--train_out", default="data/sft_train.jsonl")
    ap.add_argument("--eval_out", default="data/sft_eval.jsonl")
    ap.add_argument("--ratio", type=float, default=2.0, help="interaction examples per general example")
    ap.add_argument("--general_dataset", default="HuggingFaceH4/no_robots")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.inp)]
    pending = sum(r["review"] == "pending" for r in rows)
    if pending:
        print(f"WARNING: {pending} rows still pending review; they are excluded. Run review.py.")
    rows = [r for r in rows if r["review"] != "pending" and r["final_action"]]

    train, evals = [], []
    for r in rows:
        msgs = build_messages(r["prompt"]) + [{"role": "assistant", "content": format_action(r["final_action"])}]
        ex = {"id": r["id"], "kind": "interaction", "tag": r["tag"], "messages": msgs}
        (evals if r["split"] == "eval" else train).append(ex)

    n_general = round(len(train) / args.ratio) if args.ratio > 0 else 0
    if n_general:
        ds = datasets.load_dataset(args.general_dataset, split="train").shuffle(seed=args.seed)
        for i, row in enumerate(ds.select(range(n_general))):
            train.append({"id": f"general_{i}", "kind": "general", "tag": row.get("category", ""),
                          "messages": row["messages"]})

    random.Random(args.seed).shuffle(train)
    for path, data in [(args.train_out, train), (args.eval_out, evals)]:
        with open(path, "w") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    interaction_acts = Counter(
        json.loads(ex["messages"][-1]["content"])["action"] for ex in train if ex["kind"] == "interaction"
    )
    print(f"train: {len(train)} ({len(train) - n_general} interaction + {n_general} general) -> {args.train_out}")
    print(f"eval:  {len(evals)} interaction -> {args.eval_out}")
    print("train interaction actions:", dict(interaction_acts))


if __name__ == "__main__":
    main()
