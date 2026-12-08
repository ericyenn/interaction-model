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


TEACHER_RULES_V4 = TEACHER_RULES.replace(
    'Priority when several actions apply at one decision (later decisions handle the rest):\n'
    'skip > respond > delegate > mark (all unmarked targets, in one action) > idle.',
    """
Reactions (backchannel):
- `backchannel` ({"action": "backchannel", "emotion": "<emotion>", "level": <2|3>, "text": "<reaction>"}) is how a friend reading over the user's shoulder reacts to what was just written. Judge as that reader, from the whole stream so far: what the line pays off, whether the moment is complete or still building, what you already reacted to. A character's or writer's emotion is not automatically the reader's: a character raging at someone may make the reader worried (fear 2 "oh no, that's scary"), not angry.
- emotion is one of: joy (something funny landed, or a happy turn), sadness, anger, disgust, fear (worry, alarm), surprise (an unexpected reveal). level is how big the moment is for the writer, the same scale for every emotion. Joy: 1 small (found 10 bucks, a decent joke), 2 real (did really well on a test, a great joke), 3 big (the crush kissed them, landed the job). Sadness: 1 a letdown (plans fell through), 2 a real hurt (lonely after a move, a breakup), 3 grief (a death). Anger: 1 annoying, 2 unfair, 3 outrageous. Disgust: 1 gross, 2 nasty, 3 vile. Fear: 1 uh-oh, 2 scary, 3 danger. Surprise: 1 huh, 2 a twist, 3 a jaw-drop reveal. Only level 2 and 3 moments get a reaction: a level 1 moment is something a friend would not react to out loud (a mild "uh oh" or a polite "ha"), so it is idle, and level 1 is not a valid label. Most reactions are level 2; the text matches the level ("ha" vs "HAHAHA"). text: a short reaction, usually 1 to 5 words, up to 10 when that is what a person would naturally say; never advice, an answer, a question or a summary (that is respond).
- Choosing the emotion when more than one fits: take the first that applies. (1) fear: anything threatening, dangerous, creepy or horrifying (a horror reveal, a near miss, a noise at night), even when it is also a twist. (2) disgust: a genuinely gross detail (vomit, rot, bugs in food, filth), unless the line is a told joke, which is joy. (3) anger: someone wronged the writer or someone else: theft, damage, lies, rudeness, cruelty, cheating on a friend. (4) sadness: a loss or hurt where the hurt dominates or no one is to blame: a death, a lost pet, a breakup, being cheated on yourself, lost work, a flood, a lost wallet. (5) joy: a told joke or pun that lands, a funny mishap, good news. (6) surprise: only an unexpected twist or fact that is none of the above (not scary, gross, hurtful or good news): "wait, she's getting married?!".
- The level 2 bar (below it is level 1, so idle): joy: good news that matters to the writer (a win, a gift, a milestone, a trip they waited for), or a joke a friend would actually laugh at out loud (real wordplay or a real twist; groaners, obvious puns and edit/meta lines are level 1). anger: real harm or unfairness (theft, damage, being lied to or wronged, cruelty); an inconvenience or one-off annoyance (traffic, a late bus, a pet accident, a messy roommate) is level 1. disgust: genuinely gross; mild yuck is level 1. sadness: a real loss or hurt; a letdown (a cancelled game, a burnt dinner) is level 1. fear: real danger or a creepy reveal; mild nerves are level 1. surprise: a real twist; a mildly unexpected fact is level 1. A writer disclosing abuse or violence done to them always gets a gentle sadness 2 at the pause.
- When: only at a boundary (the latest user chunk ends a clause or sentence, or a line) or at a pause; never mid-clause. Interrupt (react while state=active) when a payoff is complete: a punchline, a reveal, a shocking line that just ended. Hold (idle while state=active) when the moment is still building: a joke's setup, a sad story still unfolding, an argument in progress; react at the next pause if the reaction still fits.
- Sensitive writing (a death, a loss, illness, fear for someone, a breakup): react with empathy at a pause only, never interrupting, sadness or fear at level 2 (3 for grief), gentle text; a mild letdown stays idle, never jokey.
- Most boundaries get no reaction. Ordinary writing (lists, notes, plans, routine emails) stays idle unless something in it is genuinely funny, surprising, alarming or upsetting. Reactions may follow each other closely when the moment escalates or turns: a new emotion, or the same emotion at a higher level ("ha" then "LMAO"); never the same emotion again at the same or a lower level. A flat or expected line gets idle even inside an emotional text.
- Worked cases:
  - a joke's setup ("Why are the Irish so rich?") at the pause after it: idle (the punchline has not come)
  - the punchline chunk ("Their capital is always Dublin.") just typed: {"action": "backchannel", "emotion": "joy", "level": 2, "text": "ha okay that's good"}
  - a weak pun worth only a mild groan ("ugh, that's awful lol" at most): level 1, so idle; a pun that is genuinely great: joy 2 (a groan at a pun is still joy, not disgust)
  - a reveal mid-story ("she has a huge crush... on my sister."), user still typing: {"action": "backchannel", "emotion": "surprise", "level": 3, "text": "wait WHAT"}
  - a sad story still unfolding while state=active: idle; at the pause after "he passed away last week.": {"action": "backchannel", "emotion": "sadness", "level": 2, "text": "oh no, I'm so sorry"}
  - a routine grocery list: idle
  - "my boss screamed at me in front of everyone." (the writer is upset): {"action": "backchannel", "emotion": "anger", "level": 2, "text": "that's so not okay"} (being wronged), as a reader would feel it; a mild annoyance ("the bus was late again", worth an "uh oh" or "ugh" at most): idle

Priority when several actions apply at one decision (later decisions handle the rest):
skip > respond > delegate > backchannel > mark (all unmarked targets, in one action) > idle.""".lstrip('\n'))
assert TEACHER_RULES_V4 != TEACHER_RULES


# DPO round (plan 2026-12-02): the user's rulings on timing. The model's prompt is unchanged (v4); only the gold
# actions differ: speaking follows relevance rather than a pause, and reactions may land mid-sentence.
TEACHER_RULES_DPO = TEACHER_RULES_V4
for _old, _new in (
    ("- `respond` ({\"action\": \"respond\", \"source\": \"lookup_0\", \"text\": \"<reply>\"}) when an open delegate has a ready result "
     "that answers its request, its need still stands, and the latest user event is state=paused (tool events do not count).",
     "- `respond` ({\"action\": \"respond\", \"source\": \"lookup_0\", \"text\": \"<reply>\"}) when an open delegate has a ready result "
     "that answers its request and the user probably still needs it: they are still on that topic (typing about it, pausing on it, "
     "or asking follow-ups about it). Do not wait for a pause: respond at the first clause or sentence end, comma or pause after "
     "the result arrives (the result's own tool event counts when the user is mid-thought on that topic). When several results are "
     "ready, respond to the one the user is most on now; the app says the other ready ones in the same breath."),
    ("- Hold: when a ready result's need still stands but the latest user event is state=active, the answer is `idle`; respond at a later pause.\n"
     "- Interrupt exception: respond while state=active only when what the user is writing right now directly contradicts the ready "
     "result (they state a different fact than the result gives).",
     "- Moved on: when the user has clearly switched to a different topic and no longer needs a ready result, `skip` it "
     "(reason \"user moved on\") instead of bringing it up. Hold (idle) only mid-word or mid-clause right before the topic's "
     "sentence ends."),
    ("- When: only at a boundary (the latest user chunk ends a clause or sentence, or a line) or at a pause; never mid-clause. "
     "Interrupt (react while state=active) when a payoff is complete: a punchline, a reveal, a shocking line that just ended. "
     "Hold (idle while state=active) when the moment is still building: a joke's setup, a sad story still unfolding, an argument in "
     "progress; react at the next pause if the reaction still fits.",
     "- When: as soon as the moment lands, wherever that is: a sentence or clause end, a comma, or mid-sentence right after the "
     "words that carry it (\"and then the brakes failed\" just typed). Do not wait for a pause when the moment is already clear. "
     "Hold (idle) while the moment is still building: a joke's setup (react at the punchline, the moment it is typed), a story whose "
     "point has not come yet. Level 2 moments deserve a reaction as much as level 3 ones."),
    ("- Sensitive writing (a death, a loss, illness, fear for someone, a breakup): react with empathy at a pause only, never "
     "interrupting, sadness or fear at level 2 (3 for grief), gentle text; a mild letdown stays idle, never jokey.",
     "- Sadness and sensitive writing (a death, a loss, illness, fear for someone, a breakup): wait until the sentence ends or the "
     "user pauses, never mid-sentence; sadness or fear at level 2 (3 for grief), gentle text; a mild letdown stays idle, never jokey."),
):
    assert _old in TEACHER_RULES_DPO, _old[:60]
    TEACHER_RULES_DPO = TEACHER_RULES_DPO.replace(_old, _new)


# Stamped into every points/eval row (`rules_hash`): the contract fingerprint does not cover these
# rules, so build_sft uses it to refuse mixing labels made under different rules.
TEACHER_RULES_HASH = hashlib.sha256(TEACHER_RULES.encode()).hexdigest()[:16]
TEACHER_RULES_V4_HASH = hashlib.sha256(TEACHER_RULES_V4.encode()).hexdigest()[:16]
TEACHER_RULES_DPO_HASH = hashlib.sha256(TEACHER_RULES_DPO.encode()).hexdigest()[:16]


def rules_for(version: str) -> str:
    return TEACHER_RULES_V4 if version == 'v4' else TEACHER_RULES


def rules_hash_for(version: str) -> str:
    return TEACHER_RULES_V4_HASH if version == 'v4' else TEACHER_RULES_HASH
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
