"""Pull real human text as style references for writing the hard eval drafts.

- WildChat-1M: real first messages people typed to a chatbot (casing, typos, run-ons)
- MS MARCO:   real search queries (how people phrase a factual need)

Writes data/style_refs/{wildchat,msmarco}.txt, one sample per line. Not used for training.

    python fetch_style_refs.py --n 400
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import datasets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="data/style_refs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    wild, seen = [], set()
    ds = datasets.load_dataset("allenai/WildChat-1M", split="train", streaming=True).shuffle(seed=args.seed)
    for row in ds:
        if row["language"] != "English" or row.get("toxic") or row.get("redacted"):
            continue
        t = " / ".join(row["conversation"][0]["content"].split("\n")).strip()
        # Short, hand-typed messages only: long ones are mostly pasted text.
        if 15 <= len(t) <= 300 and t not in seen:
            seen.add(t)
            wild.append(t)
        if len(wild) >= args.n:
            break

    marco = datasets.load_dataset("microsoft/ms_marco", "v2.1", split="validation", streaming=True)
    queries = [r["query"] for _, r in zip(range(args.n * 5), marco)]
    rng.shuffle(queries)

    (out / "wildchat.txt").write_text("\n".join(wild) + "\n")
    (out / "msmarco.txt").write_text("\n".join(queries[: args.n]) + "\n")
    print(f"wrote {len(wild)} wildchat + {min(args.n, len(queries))} msmarco samples -> {out}")


if __name__ == "__main__":
    main()
