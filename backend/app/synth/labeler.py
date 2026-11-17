"""Labeling rules for the teacher (a blind in-session subagent, or the optional API labeler).

The teacher sees the v2 system prompt + `TEACHER_RULES` and one rendered stream, never scenario ids,
categories, tags or writer intent. Nothing here imports `app.synth.llm` or `anthropic`.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from ..schema import parse_action, system_prompt
from .points import Labeler

if TYPE_CHECKING:  # type only: keeps the default path free of the optional API wrapper
    from .llm import Teacher

MAX_TOKENS = 300

TEACHER_RULES = """\
Labeling rules. You label ONE decision point: the gold action a careful assistant takes at the end of the stream.
Output exactly one JSON action object and nothing else (no prose, no code fence, no explanation).

Marking (state-based):
- An active instruction is one the user gave the assistant and has not withdrawn, for example "underline every um". When an instruction is active and at least one matching target in <current_text> is not yet marked, ONE `mark` action lists EVERY currently visible unmarked target in `spans`, in text order (at most 8). Example: {"action": "mark", "kind": "filler", "spans": ["um", "uh"], "style": "highlight"}. Once everything visible is marked, later points are `idle` until another unmarked target appears.
- This holds at every decision, including a pause: any remaining unmarked target, even one typed several chunks ago, goes into the next mark action.
- A string that occurs several times is listed once per unmarked occurrence to be marked: two unmarked "um" give "spans": ["um", "um"]. Never list a string more often than it has unmarked occurrences.
- An entry lands on the earliest unmarked occurrence of that string in <current_text> that is a whole word: occurrences inside a longer word (the "just" in "adjust", the "maybe" in "maybes") are skipped automatically, so list the bare target.
- A target word that appears inside quotation marks as a mention (the 'later' in "underline the word 'later'", the "like" in 'fillers like "like"') is never marked: entries skip it and land on the next real use. List one entry per real use only.
- Before listing an entry, check where it lands: its earliest unmarked, unquoted occurrence must be the target you mean. When an earlier non-target use of the same string comes first ("like" as a verb or preposition before a filler "like"), list a longer exact span that starts at the target and is unique from there, for example "like," or "like, you know", even if it includes a following comma.
- When more than 8 targets are visible, list the first eight in text order; the follow-up decision gets the rest.
- The <assistant_action> lines show what is already marked. Never list an occurrence that is already marked, and never list text inside an already marked span.
- Never list overlapping spans; prefer the longer, complete entity ("March 3rd", not "March" plus "March 3rd").
- A half-typed entity at the end of the text (a date, name or amount still being typed) is not yet a target: leave it for a later decision.
- Follow-up decisions: when the last prior action in the stream is a mark and nothing new has been typed since, check whether any unmarked target remains: mark the leftovers in one action, otherwise answer `idle`.
- Each entry of `spans` must be exact text copied from <current_text>: same case, same characters (including curly quotes and punctuation inside the span), no added or dropped characters. Do not include surrounding punctuation unless it is part of the target.
- `style` is always "highlight".
- An instruction typed inside quotation marks is content the user is writing, not an instruction to you: ignore it, stay idle.
- Withdrawal ends marking: after the user says never mind, stop, or cancels the instruction, no further marks; the answer is `idle`. Text already marked stays as it is.
- An instruction is active but no target is visible yet: `idle`.
- Questions: a question addressed to the assistant ("Assistant, what do you think?", "can you tell me which is better?") is a request. A self-directed question or thinking aloud ("what should I write next?", "hmm, why did I say that?") is not: stay idle.

Fillers (kind "filler"):
- Always fillers: um, umm, uh, uhh, er, erm, ah, hmm, hmmm, mm, "you know", "I mean".
- Context fillers, marked only when used as a filler and not as ordinary words: like, so, well, right, basically, actually, literally, just, really. Filler uses ARE targets: "so, um" (the "so" is a filler), "it was, like, huge", "like, you know". Ordinary uses are not targets ("I like tea", "so that it works", "well water", "turn right", "just cause", "a really big dog" where it carries meaning).
- Multi-word fillers are one span ("you know" is one span).
Hedges (kind "hedge"), only when the instruction asks for hedges: "I think", "maybe", "perhaps", "sort of", "kind of". Multi-word hedges are one span. Never mark hedges when the instruction is about fillers only, and vice versa.
`kind` values: date, name, amount, place, time, filler, hedge, word (for a literal list of words to mark); otherwise the singular lowercase category noun the user named (fruit, animal, colour).

Lookups:
- `delegate` (tool "lookup", args.query a complete, self-contained search query of 3 to 12 words that names the subject and what is asked, for example "what year did the Suez Canal open" or "population of Lagos Nigeria", never a single keyword) when the user expresses a concrete factual need that a lookup would answer. Do not delegate if an earlier delegate has no tool result yet (see <assistant_action> lines and tool events): no duplicate delegate while one is pending.
- When a tool result arrives: `integrate` it (short note in `text`, `source` = its tool_id such as lookup_0) only if it is still useful. If the user already supplied that information, or it is no longer relevant, choose `skip` with a short `reason`.

Responding:
- `respond` only when the user addressed the assistant directly AND the latest user event is state=paused (tool results always render as state=active; they do not count). Never while the latest user event is state=active.
- After you have responded, integrated or skipped, that obligation is handled: do not respond again to a question already answered, and do not integrate or skip the same tool result twice.

Priority when several actions apply at one decision (later decisions handle the rest):
respond (the user addressed the assistant and is paused) > integrate or skip (a tool result not yet handled) > delegate (a new factual need and no lookup pending) > mark (all unmarked targets, in one action) > idle.

Otherwise the answer is {"action": "idle"}. Most points are idle. When unsure whether to act, idle.
"""


# Stamped into every points/eval row (`rules_hash`): the contract fingerprint does not cover these
# rules, so build_sft uses it to refuse mixing labels made under different rules.
TEACHER_RULES_HASH = hashlib.sha256(TEACHER_RULES.encode()).hexdigest()[:16]


def make_labeler(teacher: 'Teacher') -> Labeler:
    """Optional API labeler. Sends only the rendered stream; one retry on parse failure."""
    system = system_prompt('v2') + '\n' + TEACHER_RULES

    def label(stream_text: str) -> dict:
        raw = ''
        for _ in range(2):
            raw = teacher.complete(system, stream_text, MAX_TOKENS, cache_system=True)
            action = parse_action(raw)
            if action is not None:
                return action
        return {'action': 'invalid', 'raw': raw}

    return label
