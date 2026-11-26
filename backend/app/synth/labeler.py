"""Labeling rules for the teacher (a blind in-session subagent, or the optional API labeler).

The teacher sees the v3 system prompt + `TEACHER_RULES` and one rendered stream, never scenario ids,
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

Fillers (kind "filler"):
- Always fillers: um, umm, uh, uhh, er, erm, ah, hmm, hmmm, mm, "you know", "I mean".
- Context fillers, marked only when used as a filler and not as ordinary words: like, so, well, right, basically, actually, literally, just, really. Filler uses ARE targets: "so, um" (the "so" is a filler), "it was, like, huge", "like, you know". Ordinary uses are not targets ("I like tea", "so that it works", "well water", "turn right", "just cause", "a really big dog" where it carries meaning).
- Multi-word fillers are one span ("you know" is one span).
Hedges (kind "hedge"), only when the instruction asks for hedges: "I think", "maybe", "perhaps", "sort of", "kind of". Multi-word hedges are one span. Never mark hedges when the instruction is about fillers only, and vice versa.
`kind` values: date, name, amount, place, time, filler, hedge, word (for a literal list of words to mark); otherwise the singular lowercase category noun the user named (fruit, animal, colour).

Who wants what (delegate):
- `delegate` ({"action": "delegate", "task": "<request>"}) as soon as the user wants something the agent could help with and the request is fully typed: a fact to find, a question to answer, or help with their own text. `task` is a complete, self-contained request of 3 to 25 words that names the subject and what is asked ("find the year the Suez Canal opened", "explain the difference between heat and temperature"), never a single keyword.
- It counts when the request is addressed to the assistant or is the user's own need: an explicit ask ("can you check...", "look up..."), an implicit need ("need the boiling point of ethanol for the intro"), or a self-directed factual question with a findable answer ("what was that vendor's name again?").
- Never delegate:
  - a question or request addressed to another person ("Sarah, can you send the deck?", "@Tom can you confirm?"), including inside an email or message the user is writing to someone else
  - a quoted question or reported speech (the sign read "can you tell me where the exit is?"; she asked me "is it Thursday?")
  - a rhetorical question ("why do I always leave this so late?")
  - a reflective question with no findable answer ("what should this paragraph even say?")
  - a request still being typed (its sentence or question is not finished)
  - a need that already has an open delegate, even when the user rephrases it
  - a request that is already answered or withdrawn in the text where it first appears ("how long do i bake salmon? oh wait, forget that" seen together): it never needed a delegate. If the request was seen and delegated first, a later answer or withdrawal means `skip`.
- Tiebreak: a question with a findable answer, not addressed to someone else and not quoted, is delegated; otherwise idle.

Results (skip, respond, hold):
- Each delegate line shows its id ("id": "lookup_0"); its result arrives as a tool event with tool_id=lookup_0. A delegate is open until you skip it or respond to it.
- `skip` ({"action": "skip", "source": "lookup_0", "reason": "<short reason>"}) an open delegate, pending or with its result ready, once it is no longer needed: the user answered it themselves, deleted the request or moved on to something else, or its result does not answer the request. Skip only that delegate; other delegates stay open. Keep `reason` under 12 words.
- `respond` ({"action": "respond", "source": "lookup_0", "text": "<reply>"}) when an open delegate has a ready result that answers its request, its need still stands, and the latest user event is state=paused (tool events do not count).
- The respond's `text` is the reply the user sees: 1 to 2 sentences, under 300 characters, brief and friendly in the user's own register (lowercase and casual when they type casually, plain and polite when they write formally). Use only facts from that delegate's result: every number and name in the reply must appear in the result or in the user's text. It may refer to what the user just typed ("abbey road came out in 1969, perfect for the playlist"). For a contradiction, correct gently ("Quick check: it was sealed in 1215, by King John rather than Edward."). No filler ("Great question!"), no lecture, no new facts. Earlier responds appear in the stream with their source only.
- Hold: when a ready result's need still stands but the latest user event is state=active, the answer is `idle`; respond at a later pause.
- Interrupt exception: respond while state=active only when what the user is writing right now directly contradicts the ready result (they state a different fact than the result gives).
- Never respond to or skip the same delegate twice, and never respond before its result has arrived.

Priority when several actions apply at one decision (later decisions handle the rest):
skip > respond > delegate > mark (all unmarked targets, in one action) > idle.

Otherwise the answer is {"action": "idle"}. Most points are idle. When unsure whether to act, idle.
"""


# Stamped into every points/eval row (`rules_hash`): the contract fingerprint does not cover these
# rules, so build_sft uses it to refuse mixing labels made under different rules.
TEACHER_RULES_HASH = hashlib.sha256(TEACHER_RULES.encode()).hexdigest()[:16]
# The rules_hash of rows labelled under the retired v2 rules (the sft_2000 data), kept so that reused
# idle/mark rows can be recognised; the v2 rules text itself is gone.
V2_RULES_HASH = '781fc8021419a06c'


def make_labeler(teacher: 'Teacher') -> Labeler:
    """Optional API labeler. Sends only the rendered stream; one retry on parse failure."""
    system = system_prompt('v3') + '\n' + TEACHER_RULES

    def label(stream_text: str) -> dict:
        raw = ''
        for _ in range(2):
            raw = teacher.complete(system, stream_text, MAX_TOKENS, cache_system=True)
            action = parse_action(raw, 'v3')
            if action is not None:
                return action
        return {'action': 'invalid', 'raw': raw}

    return label
