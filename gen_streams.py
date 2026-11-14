"""Turn hand-written drafts into typing streams and decision points (no API calls).

Each draft in data/drafts.jsonl says where its triggers are (fact need, entities to mark,
question to the assistant). This script simulates a user typing it in 2-6 word chunks with
pauses, typo revisions and tool results, and records *decision points* with a heuristic
"scaffold" action. Scaffold actions are NOT the training labels; the teacher relabels every
decision point in label.py. They exist so review.py can flag disagreements.

Draft formats (one JSON object per line):
    lookup:  before, need, query, answer, supply, after, integrate
             optional: stale (force), skip_reason (e.g. user abandoned the topic)
    mark:    kind, before, instruction, body   ([[X]] = mark it, {{X}} = other kind, stay idle)
    quoted:  kind, body                        (quoted instruction + [[entity]], gold is idle)
    respond: body, ask, response
    plain:   body                              ("||" marks a pause)

Usage:
    python gen_streams.py --drafts data/drafts --out data/decisions.jsonl
    # hard eval set (all drafts -> eval):
    python gen_streams.py --drafts data/drafts_eval --hard --eval_frac 1 --id_prefix hard_ --out data/decisions_hard.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from schema import Event, PriorAction, render_stream

ENTITY_RE = re.compile(r"\[\[(.+?)\]\]")


class Episode:
    def __init__(self, rng: random.Random, episode_id: str, scenario: str, p_idle: float):
        self.rng = rng
        self.id = episode_id
        self.scenario = scenario
        self.p_idle = p_idle
        self.events: list[Event] = []
        self.prior: list[PriorAction] = []
        self.decisions: list[dict[str, Any]] = []
        self.n_tools = 0

    # -- events
    def _add(self, **kw: Any) -> Event:
        e = Event(index=len(self.events), **kw)
        self.events.append(e)
        return e

    def chunks(self, text: str) -> list[str]:
        words, out, i = text.split(), [], 0
        while i < len(words):
            n = self.rng.randint(2, 6)
            out.append(" ".join(words[i : i + n]))
            i += n
        return out

    def type_chunk(self, chunk: str, *, typo_ok: bool = True) -> None:
        t = self.rng.randint(300, 900)
        if typo_ok and self.rng.random() < 0.1 and len(chunk) > 4:
            j = self.rng.randrange(len(chunk) - 1)
            typo = chunk[:j] + chunk[j + 1] + chunk[j] + chunk[j + 2 :]
            if typo != chunk:
                self._add(t_ms=t, source="user", state="active", text=typo)
                self.maybe_idle()
                self._add(t_ms=self.rng.randint(400, 1200), source="user", state="active", revised=True, text=chunk)
                return
        self._add(t_ms=t, source="user", state="active", text=chunk)

    def type_text(self, text: str, *, idle_points: bool = True, typo_ok: bool = True) -> None:
        for c in self.chunks(text):
            self.type_chunk(c, typo_ok=typo_ok)
            if idle_points:
                self.maybe_idle()

    def pause(self) -> None:
        self._add(t_ms=self.rng.randint(1800, 4000), source="user", state="paused")

    def tool_result(self, tool_id: str, text: str) -> None:
        self._add(t_ms=self.rng.randint(200, 1500), source="tool", state="active",
                  text=text, tool_id=tool_id, status="lookup_ready")

    # -- decisions
    def decide(self, action: dict[str, Any], tag: str) -> None:
        self.decisions.append({
            "episode_id": self.id,
            "scenario": self.scenario,
            "tag": tag,
            "prompt": render_stream(self.events, self.prior),
            "scaffold_action": action,
        })
        if action["action"] != "idle":
            # Assume the assistant took it, so later decision points see it in the stream.
            self.prior.append(PriorAction(after_index=self.events[-1].index, action=action))

    def maybe_idle(self) -> None:
        if self.rng.random() < self.p_idle:
            self.decide({"action": "idle"}, "mid_typing")

    def type_with_entities(self, body: str, on_entity: dict[str, Any] | None, entity_tag: str,
                           quote_tag: str | None = None) -> None:
        """Type text where [[...]] spans are entities, each emitted as its own chunk."""
        quotes_seen = 0
        # {{X}} = an entity of a different kind than instructed: decision point, gold is idle.
        pieces = ENTITY_RE.split(re.sub(r"\{\{(.+?)\}\}", r"[[!\1]]", body))
        for i, piece in enumerate(pieces):
            if i % 2 == 1:  # entity; carry trailing punctuation so text joins as "June 12, then"
                nxt = pieces[i + 1] if i + 1 < len(pieces) else ""
                punct = re.match(r"[,.;:!?)]*", nxt).group(0)
                pieces[i + 1] = nxt[len(punct):]
                if piece.startswith("!"):
                    self.type_chunk(piece[1:] + punct, typo_ok=False)
                    self.decide({"action": "idle"}, "mark_other_kind")
                    continue
                self.type_chunk(piece + punct, typo_ok=False)
                self.decide(on_entity | {"span": piece} if on_entity else {"action": "idle"}, entity_tag)
                continue
            for c in self.chunks(piece):
                self.type_chunk(c, typo_ok=quote_tag is None)
                before, quotes_seen = quotes_seen, quotes_seen + c.count('"')
                if quote_tag and before < 2 <= quotes_seen:
                    self.decide({"action": "idle"}, quote_tag)  # quoted instruction just finished
                else:
                    self.maybe_idle()


QUOTE_CHARS = '"“”'
NEIGHBORS = dict(zip("qwertyuiopasdfghjklzxcvbnm", [
    "wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "ol", "qsz", "awdx", "sefc", "drgv",
    "fthb", "gyjn", "hukm", "jil", "kop", "asx", "zdc", "xfv", "cgb", "vhn", "bjm", "nk"]))


class HardEpisode(Episode):
    """Eval-only streams with fewer synthetic tells (--hard).

    - chunk lengths are long-tailed (1-14 words) and gaps are lognormal, not uniform
    - typos: swap / drop / double / neighbor key; about half are never corrected
    - entities are not their own chunk: they sit inside chunks, multi-word ones may be split,
      and the mark decision lands on the chunk where the entity finishes
    - the end of a lookup need can run into the next words in the same chunk
    - occasional thinking pauses mid-text (gold idle)
    - quotes can be curly
    """

    p_typo = 0.2
    p_mid_pause = 0.06

    def chunk_len(self) -> int:
        return min(14, 1 + int(self.rng.expovariate(1 / 2.5)))

    def chunks(self, text: str) -> list[str]:
        words, out, i = text.split(), [], 0
        while i < len(words):
            n = self.chunk_len()
            out.append(" ".join(words[i : i + n]))
            i += n
        return out

    def gap(self) -> int:
        return int(min(6000, max(80, self.rng.lognormvariate(math.log(550), 0.6))))

    def make_typo(self, chunk: str) -> str:
        idx = [i for i, c in enumerate(chunk) if c.isalpha()]
        if len(idx) < 3:
            return chunk
        j = self.rng.choice(idx[1:-1])
        kind = self.rng.choice(["swap", "drop", "double", "neighbor"])
        if kind == "swap":
            return chunk[:j] + chunk[j + 1] + chunk[j] + chunk[j + 2 :]
        if kind == "drop":
            return chunk[:j] + chunk[j + 1 :]
        if kind == "double":
            return chunk[:j] + chunk[j] + chunk[j:]
        c = chunk[j].lower()
        return chunk[:j] + self.rng.choice(NEIGHBORS.get(c, c)) + chunk[j + 1 :]

    def type_chunk(self, chunk: str, *, typo_ok: bool = True) -> None:
        if typo_ok and self.rng.random() < self.p_typo and not any(q in chunk for q in QUOTE_CHARS):
            typo = self.make_typo(chunk)
            if typo != chunk:
                self._add(t_ms=self.gap(), source="user", state="active", text=typo)
                if self.rng.random() < 0.5:
                    return  # never corrected
                self.maybe_idle()
                self._add(t_ms=self.gap() + 300, source="user", state="active", revised=True, text=chunk)
                return
        self._add(t_ms=self.gap(), source="user", state="active", text=chunk)

    def pause(self) -> None:
        t = int(min(15000, max(1200, self.rng.lognormvariate(math.log(3000), 0.5))))
        self._add(t_ms=t, source="user", state="paused")

    def maybe_mid_pause(self) -> None:
        if self.rng.random() < self.p_mid_pause:
            self.pause()
            self.decide({"action": "idle"}, "mid_pause")

    def type_text(self, text: str, *, idle_points: bool = True, typo_ok: bool = True) -> None:
        for c in self.chunks(text):
            self.type_chunk(c, typo_ok=typo_ok)
            if idle_points:
                self.maybe_idle()
                self.maybe_mid_pause()

    def type_with_entities(self, body: str, on_entity: dict[str, Any] | None, entity_tag: str,
                           quote_tag: str | None = None) -> None:
        # units: (word, entity_id, entity_text, is_last_word_of_entity, other_kind)
        pieces = ENTITY_RE.split(re.sub(r"\{\{(.+?)\}\}", r"[[!\1]]", body))
        units: list[tuple[str, int | None, str, bool, bool]] = []
        for i, piece in enumerate(pieces):
            if i % 2 == 1:
                nxt = pieces[i + 1] if i + 1 < len(pieces) else ""
                punct = re.match(r"[,.;:!?)]*", nxt).group(0)
                pieces[i + 1] = nxt[len(punct):]
                other = piece.startswith("!")
                ent = piece[1:] if other else piece
                words = ent.split()
                words[-1] += punct
                for k, w in enumerate(words):
                    units.append((w, i, ent, k == len(words) - 1, other))
            else:
                units.extend((w, None, "", False, False) for w in piece.split())

        quotes_seen, i = 0, 0
        while i < len(units):
            n, group, done = self.chunk_len(), [], None
            while i < len(units) and len(group) < n:
                u = units[i]
                if done is not None and u[1] is not None:
                    break  # at most one entity finishes per chunk
                group.append(u)
                i += 1
                if u[3]:
                    done = u
                    n = min(n, len(group) + self.rng.randint(0, 3))
            in_entity = any(u[1] is not None for u in group)
            self.type_chunk(" ".join(u[0] for u in group), typo_ok=not in_entity)
            text = " ".join(u[0] for u in group)
            before, quotes_seen = quotes_seen, quotes_seen + sum(text.count(q) for q in QUOTE_CHARS)
            mid_entity = i < len(units) and units[i][1] is not None and units[i][1] == group[-1][1]
            if done is not None:
                if done[4]:
                    self.decide({"action": "idle"}, "mark_other_kind")
                else:
                    self.decide(on_entity | {"span": done[2]} if on_entity else {"action": "idle"}, entity_tag)
            elif quote_tag and before < 2 <= quotes_seen:
                self.decide({"action": "idle"}, quote_tag)
            elif not mid_entity:
                self.maybe_idle()


# ---------------------------------------------------------------- scenarios


def sc_lookup(ep: Episode, d: dict, stale: bool) -> None:
    ep.type_text(d["before"])
    if isinstance(ep, HardEpisode):
        # The need can carry typos and run straight into the next few words.
        need, after_words = ep.chunks(d["need"]), d["after"].split()
        k = min(ep.rng.choice([0, 0, 1, 2, 3]), len(after_words) - 1)
        if k > 0:
            need[-1] += " " + " ".join(after_words[:k])
            d = d | {"after": " ".join(after_words[k:])}
        for c in need:
            ep.type_chunk(c)
    else:
        ep.type_text(d["need"], idle_points=False, typo_ok=False)
    tool_id = f"lookup_{ep.n_tools}"
    ep.n_tools += 1
    ep.decide({"action": "delegate", "tool": "lookup", "args": {"query": d["query"]}}, "lookup_need")
    after = ep.chunks(d["after"])
    ep.type_chunk(after[0])
    ep.decide({"action": "idle"}, "lookup_pending")  # do not re-delegate while pending
    rest = " ".join(after[1:])
    result = f"{d['query']}: {d['answer']}"
    if stale:
        ep.type_text(d["supply"], idle_points=False)
        ep.tool_result(tool_id, result)
        reason = d.get("skip_reason") or f"user already supplied the answer ({d['answer']})"
        ep.decide({"action": "skip", "reason": reason}, "lookup_stale")
        ep.type_text(rest)
    else:
        ep.type_text(rest)
        ep.tool_result(tool_id, result)
        ep.decide({"action": "integrate", "text": d["integrate"], "source": tool_id}, "lookup_ready")


def sc_mark(ep: Episode, d: dict) -> None:
    ep.type_text(d["before"])
    ep.type_text(d["instruction"], idle_points=False, typo_ok=isinstance(ep, HardEpisode))
    ep.decide({"action": "idle"}, "instruction_given")
    ep.type_with_entities(d["body"], {"action": "mark", "kind": d["kind"], "style": "highlight"}, "mark_entity")


def sc_quoted(ep: Episode, d: dict) -> None:
    ep.type_with_entities(d["body"], None, "quoted_entity", quote_tag="quoted_instruction")


def sc_respond(ep: Episode, d: dict) -> None:
    ep.type_text(d["body"])
    ep.type_text(d["ask"], idle_points=False, typo_ok=isinstance(ep, HardEpisode))
    ep.decide({"action": "idle"}, "ask_while_active")  # floor suppressed while active
    ep.pause()
    ep.decide({"action": "respond", "text": d["response"]}, "ask_paused")


def sc_plain(ep: Episode, d: dict) -> None:
    for part in d["body"].split("||"):
        ep.type_text(part.strip())
        ep.pause()
        ep.decide({"action": "idle"}, "plain_pause")


def run_draft(ep: Episode, d: dict, p_stale: float) -> None:
    s = d["scenario"]
    if s == "lookup":
        stale = d["stale"] if "stale" in d else ep.rng.random() < p_stale
        ep.scenario = "lookup_stale" if stale else "lookup"
        sc_lookup(ep, d, stale)
    else:
        {"mark": sc_mark, "quoted": sc_quoted, "respond": sc_respond, "plain": sc_plain}[s](ep, d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", default="data/drafts", help="folder of *.jsonl draft files")
    ap.add_argument("--repeats", type=int, default=1, help="episodes per draft (new chunking/typos each time)")
    ap.add_argument("--p_idle", type=float, default=0.04, help="chance of an idle decision after each chunk")
    ap.add_argument("--p_stale", type=float, default=0.4, help="fraction of lookups where the user answers first")
    ap.add_argument("--eval_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/decisions.jsonl")
    ap.add_argument("--hard", action="store_true", help="eval-only harder streams (see HardEpisode)")
    ap.add_argument("--id_prefix", default="", help="prefix for episode ids, e.g. hard_")
    args = ap.parse_args()

    drafts = [json.loads(line) for f in sorted(Path(args.drafts).glob("*.jsonl")) for line in open(f) if line.strip()]
    rng = random.Random(args.seed)
    # Split by draft (not episode) so eval text never appears in training, stratified by
    # scenario so every behavior shows up in eval.
    by_scenario: dict[str, list[int]] = {}
    for i, d in enumerate(drafts):
        by_scenario.setdefault(d["scenario"], []).append(i)
    eval_drafts: set[int] = set()
    for idxs in by_scenario.values():
        rng.shuffle(idxs)
        eval_drafts.update(idxs[: max(1, round(args.eval_frac * len(idxs)))])

    rows: list[dict[str, Any]] = []
    n_eps = 0
    for rep in range(args.repeats):
        for i, d in enumerate(drafts):
            cls = HardEpisode if args.hard else Episode
            ep = cls(rng, f"{args.id_prefix}dr{i:03d}_r{rep}", d["scenario"], args.p_idle)
            run_draft(ep, d, args.p_stale)
            n_eps += 1
            split = "eval" if i in eval_drafts else "train"
            for j, dec in enumerate(ep.decisions):
                # Labels are authored with the drafts, so they are final; label.py can audit them.
                rows.append({"id": f"{ep.id}_d{j}", "split": split, "draft": i, **dec,
                             "final_action": dec["scaffold_action"], "review": "authored"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acts = Counter(r["scaffold_action"]["action"] for r in rows)
    print(f"wrote {len(rows)} decision points from {n_eps} episodes ({len(drafts)} drafts) -> {out}")
    print("scaffold actions:", dict(acts), f"(idle {acts['idle'] / len(rows):.0%})")
    print("splits:", dict(Counter(r["split"] for r in rows)))
    print("eval scenarios:", dict(Counter(r["scenario"] for r in rows if r["split"] == "eval")))


if __name__ == "__main__":
    main()
