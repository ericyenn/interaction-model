# Teaching a small model when to speak

Most writing assistants wait for you to ask. You type, you stop, you press a button, and an answer appears.
This project explores the opposite: a model that sits beside you while you write, stays quiet most of the time,
and acts on its own when the moment is right. It looks something up when you wonder about it out loud,
annotates your writing when you ask, and reacts ("oh, I'm so sorry") when you write something that deserves a
reaction.

The hard part isn't generating text. It's **timing**. The model has to decide many times a minute whether
*this* moment is the one to act, and most of the time the right answer is to do nothing.

## What it does

As you type, the model reads a live stream of your writing and, at every moment, picks exactly one action:

| Action | What it does | When |
|---|---|---|
| idle | nothing | almost always |
| annotate | highlights or underlines parts of your text | after an instruction like "underline filler words" |
| lookup | hands a question to a separate agent | you want to know something findable |
| skip | drops a lookup that's no longer needed | you answered it yourself, deleted it or moved on |
| speak | tells you what the lookup found, in a sentence or two | the answer is ready and you've paused |
| backchannel | a short reaction with an emotion and an intensity | you wrote something that clearly deserves one |

What the model says appears in a box above where you type, one thing at a time: each new thing it says replaces
the one before.

The interaction model is `Qwen/Qwen3.6-35B-A3B` with a LoRA adapter (rank 32) trained on
[Tinker](https://thinkingmachines.ai/tinker/). It only decides *when* to act and *what kind* of action to take.
A separate agent does the slow work of answering lookups, and the interaction model decides when to bring the
answer up.

The rest of this page walks through how it was built, step by step, including what went wrong.

---

## Step 1: A playground and a baseline

We started with a web page before any training: a text box, Live / Pause / Step controls, and a side panel
showing how the model scores each action at every decision. First it ran the plain base model with a prompt,
then a friend's fine-tuned checkpoint that already knew how to annotate.

**What we learned.** Timing broke everything. While someone keeps typing, the text changes under the model,
so a decision about an old version of the text is stale. With the first setup, **about 90% of decisions were
thrown away as stale**. The first decision of a session also paid a cold start of about 14 seconds. Both shaped
the next step: the model needed a precise, stable picture of the typing, and the app needed to decide more
cleverly about *when* to ask it anything.

## Step 2: The chunker (turning typing into a stream)

The model never sees keystrokes. The page samples the **whole text box** on a fixed clock, and the backend turns
each sample into at most one event. This "input contract" is frozen and versioned, so the training data and the
live app always produce byte-identical streams.

**The sampling clock**

| | |
|---|---|
| first sample | 350 ms after the first edit of a burst |
| while typing | every 650 ms, on a fixed beat (+350, +1000, +1650 ms, …), only if something changed |
| pause | 1.8 s after the last edit, always sent |

Because 650 ms is shorter than 1.8 s, the last edit of a burst is always carried by a tick before the pause, so
the `paused` event's quiet time is always between about 1.15 and 1.8 s.

**Turning samples into events**

- **Whole words only.** While typing, everything after the last space is held back, so the model never sees
  half a word. The pause sample brings in the last word.
- **New words** become one `user` chunk, usually 1 to 6 words per sampling window (a paste is one chunk).
- **A change to the latest chunk** (a backspace, a finished word) becomes a `revised` chunk carrying the full
  new text of that chunk.
- **An edit further back** restarts the stream from the full current text, carrying the model's earlier
  actions and lookup results along so it doesn't forget what it already did.
- **A pause** adds a `paused` event. **A lookup result** adds a `tool` event. The model's own earlier actions
  appear as `<assistant_action>` lines where they happened.

Every event records the milliseconds since the previous one, and the prompt ends with the full current text:

```text
<stream_event index=0 t+0ms source=user state=active revised=false>
writing up the kids' homeschool unit on oceans this week. need which ocean the sargasso sea is in ...
</stream_event>
<assistant_action after=0>{"action": "delegate", "task": "find which ocean the Sargasso Sea is in", "id": "lookup_0"}</assistant_action>
<stream_event index=1 t+0ms source=tool state=active revised=false tool_id=lookup_0>
The Sargasso Sea is in the North Atlantic Ocean and is the only sea with no land boundary.
</stream_event>
...
<stream_event index=6 t+1701ms source=user state=paused revised=false>
</stream_event>
<current_text> ... </current_text>
<PREDICT_THIS_ACTION>
```

**Deciding when to decide.** There is no timer. A new event asks for a decision, but only one decision runs
at a time: events that arrive meanwhile fold into a single follow-up decision on the latest stream. A decision
that comes back after the text moved is dropped, except annotations (re-found in the current text) and
lookups, skips, speech and reactions (which are allowed to interrupt).

**The prompt cap.** Prompts are capped at 3,000 tokens. Past that, the oldest events are dropped, except the
first three (usually the instruction) and the model's earlier actions, which are never dropped.

**Struggles.** The rules took four revisions to get right. The hardest was restarts: early versions wiped
the model's history whenever you edited an earlier sentence, so it would annotate the same words again or
forget an open lookup. Every recorded live session can now be replayed into the stream builder and must
reproduce exactly what the model saw, byte for byte, which is what caught most of these bugs.

## Step 3: Making data that doesn't exist

There is no dataset of "the right moment to interrupt someone", so we built one in three parts.

1. **Scenarios.** Each describes one typing session: what the person writes, any instruction or request, and
   the lookup results that will arrive (with their delay).
2. **A typing simulator** types each scenario like a person: pauses, typos and revisions, calibrated against
   19 real typing traces (for example, 71% of real deletions removed one word or less), and sampled on the same
   clock as the browser, through the same stream builder. It also simulates the model's own latency, so
   decisions land where they would in the app.
3. **Claude as the labeler.** Claude labels the interesting moments, reading only the rules and the stream,
   never the scenario, so the label can only come from what the model will actually see. Every label is
   checked automatically: the right lookup ids, no speaking while a thought is still being typed, annotations
   that point at text that exists.

The first dataset had **4,483 labeled points**. We trained on 2,000 interaction points plus 1,000 general chat
rows (so the model keeps writing normally):

| idle | annotate | lookup | integrate | speak | skip |
|---|---|---|---|---|---|
| 1,163 | 398 | 196 | 145 | 56 | 42 |

## Step 4: The first model, and why we redesigned the actions

The first checkpoint (sft_2000) learned the common cases well: it stayed idle on about 99% of quiet moments
and annotated with good precision. But **lookups, skips and speaking didn't behave as intended.** Looking at
the table above, the reason is plain: speaking and skipping had only 56 and 42 examples. There was also a
sixth action, *integrate* (quietly holding a fact), whose boundary with *speak* was never clear, even to the
labeler.

So we rewrote the behavior rules before generating more data:

- **lookup fires early**, as soon as a request is fully typed, and never for questions aimed at other people,
  quoted questions or rhetorical ones.
- **skip** cancels a lookup once it's no longer needed.
- **speak** brings up a ready result once you've paused, or interrupts while you're typing only if you're
  writing something the result contradicts.
- **integrate was dropped.**

## Step 5: Filling the lookup holes

Instead of hand-writing categories, we built a **factor grid**: 24 hand-written seed scenarios, one per
behavior, crossed with factors like a deleted request, a second request, a request to someone else, or text
that contradicts the result. That gave 11 groups and about 480 scenarios (266 adapted from the old data, 214
new). We removed the ones that needed personal facts no lookup could know, leaving 465.

The simulator only asked for labels at informative moments (the first time each cue appears, every lookup
result, a few typing and pause points per open lookup), capped at 12 per session. The dataset:

- **823 new rows:** lookup 295, idle 236, speak 167, skip 125
- **600 replay rows:** old idle and annotate examples, so the model wouldn't forget them
- **500 general chat rows**

We trained twice here. The first run (sft_v3) learned *when* to speak but only pointed at which result to show,
so the reply was just the raw lookup answer. The second (sft_v3b) writes the reply itself: one or two sentences, in your register,
using only facts from the result. We checked every reply in the data for grounding (every name and number
must appear in the result or your text).

**Hardest holes.** Lookups and skips became nearly perfect on held-out data (71/71 and 27/28). Two things
stayed hard: **idle over-triggering** (about 20 of 100 quiet moments got a lookup or a reply) and
**interrupts**, where the model should speak up mid-typing because you're writing something its result
contradicts.

## Step 6: Making it fast enough to feel live

On Tinker, each decision took about **2.5 seconds**, too slow to feel like someone reading along. We merged
the adapter into the base model once and served it on Modal with SGLang on two A100s, where a decision takes
**a few hundred milliseconds** once warm. Lookups, which first went to a web search API, now go to the base
model on Tinker, answering in one sentence or saying "not found" (failed lookups are dropped silently,
matching training).

## Step 7: Teaching it to react

The extension: a live reader that reacts while you write. One new action, **backchannel**, carries an emotion
(joy, sadness, anger, disgust, fear or surprise), a level, and up to 10 words of text.

**Where the texts came from.** Short personal stories (EmpatheticDialogues, ISEAR), everyday stories (Reddit
TIFU), short story collections, emotion-labeled comments (GoEmotions), jokes, and two-sentence horror and sad
stories (good for a twist at the end). The Reddit texts were screened first (930 screened, 813 kept), and any
session with offensive, sexual, abusive or self-harm content was flagged and left out of training.

**Rules we changed along the way.**

- **Levels.** Each emotion got an anchored 1–3 scale ("got $10" is 1, "did really well on a test" is 2, "landed
  the job" is 3). Level 1 turned out to be noise, so it became idle: the model only reacts at 2 and 3.
- **No spacing rule.** We first required a gap between reactions, then dropped it. Instead, a repeated
  emotion is only allowed at a higher level.
- **Only asking at the right moments.** Labels were only requested at clause or sentence ends and pauses;
  everything mid-clause is idle.

**Batches.** We labeled four batches. The first gave only 111 usable reactions, because most everyday text
isn't reaction-worthy. The second targeted 1,000 strong texts (horror, sad stories, jokes) and gave 478, but
420 of its sessions had to be flagged for content. Two more batches topped up and balanced the emotions. The
totals were **1,365 reactions and 4,223 idle points**, and we selected about 1,700 balanced points from
them, with joy and fear capped at 24% each.

**Struggles.**

- **Emotion imbalance.** Joy appeared 591 times and surprise only 87. Surprise stayed the hardest emotion to
  find good examples of: a true surprise usually needs a setup and a twist, and most texts don't have one.
- **The longer prompt.** Adding reactions made the system prompt longer, which pushed 199 older training
  streams over the 3,000-token cap. We trimmed them the same way the app trims, rather than dropping them.
- **Forgetting.** The first reaction model (sft_v4) got worse at annotating (recall 0.83 → 0.78) because
  annotation examples were a smaller share of the new data.
- **Timing within a sentence.** It reacted well after you paused (140 of 161) but poorly while you were
  still typing (9 of 17), and it missed many jokes, reacting before the punchline or not at all.
- **Infrastructure.** Training stopped at step 80 when Tinker's free checkpoint storage filled up. We added a
  cleanup script and resumed from the last checkpoint.

## Step 8: Fixing the labels, not adding data

sft_v4 seemed to pick the wrong emotion 18% of the time. Reading the errors, most weren't model mistakes. Is a
cockroach in your apartment fear or disgust? Is "my wife cheated" sadness or anger? The labels themselves
disagreed with each other. More data wouldn't fix that, so we redid the SFT:

1. **Clearer rules** for ambiguous cases: when more than one emotion fits, fear wins, then disgust, anger,
   sadness, joy and surprise, and good news counts as joy even when it's unexpected. Plus a clearer bar for
   level 2.
2. **A relabel** of every reaction and every sentence-end idle point (3,739 candidates), which changed 198
   labels. Weak puns and mild annoyances became idle, and reactions placed before a joke's punchline moved to
   the punchline.
3. **A gap batch** of 272 new reactions aimed at the holes: surprise, joy and sadness in personal journal
   entries, and gentle reactions to sensitive stories.
4. **123 extra annotation examples** to undo the forgetting.
5. **One training epoch instead of two**, because the second epoch of sft_v4 had started to overfit.
6. **A fairer eval.** Each held-out reaction now lists every emotion a reasonable person might pick: 114 of the
   197 have more than one.

The final training set has 3,801 rows: 987 reactions, 987 idle points, 1,404 replayed rows from the earlier
model, 300 general chat rows and the 123 extra annotation rows.

## What was hardest, by stage

| Stage | The hole that was hardest to fill |
|---|---|
| Chunker | restarts: keeping the model's memory when you edit earlier text |
| First model | speaking and skipping, with too few examples and a blurry integrate action |
| Lookups | interrupting mid-typing on a contradiction, and staying idle (about 1 in 5 quiet moments over-triggered) |
| Reactions | surprise, jokes (reacting at the punchline), and reacting while you're still typing |
| Relabel | the model reacting too eagerly before a thought is finished |

## Next

Preference training (DPO) on the moments the model still gets wrong, especially reacting before you've
finished a thought, followed by the final evaluation.
