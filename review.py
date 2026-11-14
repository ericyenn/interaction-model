"""Manually review teacher labels (the post reviewed every batch by hand).

By default this walks through the decision points where the teacher disagrees with the
scaffold or produced an unparseable output. For each one, choose:
    [a] accept teacher   [s] use scaffold   [e] type a JSON action   [d] drop   [q] save & quit
Everything else is auto-accepted. Use --all to review every row.

Usage:
    python review.py --path data/labeled.jsonl [--all]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from schema import format_action, parse_action


def tail(prompt: str, n_lines: int = 18) -> str:
    return "\n".join(prompt.splitlines()[-n_lines:])


def needs_review(r: dict, review_all: bool) -> bool:
    if r["review"] != "pending":
        return False
    t = r["teacher_action"]
    return review_all or t is None or t["action"] != r["scaffold_action"]["action"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/labeled.jsonl")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.path)]
    todo = [r for r in rows if needs_review(r, args.all)]
    print(f"{len(todo)} rows to review ({len(rows)} total)\n")

    for i, r in enumerate(todo):
        print("=" * 80)
        print(f"[{i + 1}/{len(todo)}] {r['id']}  scenario={r['scenario']}  tag={r['tag']}")
        print(tail(r["prompt"]))
        print("-" * 80)
        print("scaffold:", format_action(r["scaffold_action"]))
        print("teacher: ", format_action(r["teacher_action"]) if r["teacher_action"] else f"UNPARSEABLE: {r['teacher_raw']!r}")
        while True:
            c = input("[a]ccept teacher / [s]caffold / [e]dit / [d]rop / [q]uit > ").strip().lower()
            if c == "a" and r["teacher_action"]:
                r["final_action"], r["review"] = r["teacher_action"], "accepted"
            elif c == "s":
                r["final_action"], r["review"] = r["scaffold_action"], "scaffold"
            elif c == "e":
                a = parse_action(input("JSON action: "))
                if a is None:
                    print("invalid action, try again")
                    continue
                r["final_action"], r["review"] = a, "edited"
            elif c == "d":
                r["final_action"], r["review"] = None, "dropped"
            elif c == "q":
                break
            else:
                continue
            break
        if c == "q":
            break
    else:
        # Finished the queue: everything not explicitly reviewed is auto-accepted.
        for r in rows:
            if r["review"] == "pending":
                r["review"] = "auto" if r["teacher_action"] else "dropped"
                r["final_action"] = r["teacher_action"]

    with open(args.path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\nreview status:", dict(Counter(r["review"] for r in rows)))
    print("final actions:", dict(Counter(r["final_action"]["action"] if r["final_action"] else "-" for r in rows)))


if __name__ == "__main__":
    main()
