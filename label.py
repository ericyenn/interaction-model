"""Relabel every decision point with a stronger teacher model sampled through Tinker.

Usage:
    python label.py --inp data/decisions.jsonl --out data/labeled.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import tinker

from schema import SYSTEM_PROMPT, TEACHER_GUIDE
from tinker_utils import get_renderer, sample_actions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/decisions.jsonl")
    ap.add_argument("--out", default="data/labeled.jsonl")
    ap.add_argument("--teacher", default="Qwen/Qwen3-235B-A22B-Instruct-2507")
    ap.add_argument("--limit", type=int, default=None, help="only label the first N rows (smoke test)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.inp)][: args.limit]
    print(f"labeling {len(rows)} decision points with {args.teacher}")

    service = tinker.ServiceClient()
    client = service.create_sampling_client(base_model=args.teacher).result()
    renderer = get_renderer(args.teacher)
    outputs = sample_actions(client, renderer, [r["prompt"] for r in rows], SYSTEM_PROMPT + TEACHER_GUIDE)

    n_agree = n_bad = 0
    with Path(args.out).open("w") as f:
        for r, (raw, action) in zip(rows, outputs):
            r["teacher_raw"] = raw
            r["teacher_action"] = action
            # final_action is what training uses; review.py can override it.
            r["final_action"] = action
            r["review"] = "pending"
            n_bad += action is None
            n_agree += action is not None and action["action"] == r["scaffold_action"]["action"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acts = Counter(o[1]["action"] if o[1] else "UNPARSEABLE" for o in outputs)
    print(f"wrote {args.out}")
    print("teacher actions:", dict(acts))
    print(f"agree with scaffold on action type: {n_agree}/{len(rows)}; unparseable: {n_bad}")
    print("next: python review.py")


if __name__ == "__main__":
    main()
