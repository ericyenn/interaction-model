# Teaching a small model when to speak

<p align="center"><a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" width="640" alt="Demo of the interaction model reacting while someone types"></a></p>

Turn-based messaging isn't natural for how we think and communicate. Inspired by Thinking Machines' interaction model, I decided to create my own text based interaction model with the goal of simulating how I would like to see agents communicating with us in the future.

## Interaction Model

The interaction model is `Qwen/Qwen3.6-35B-A3B` with a LoRA adapter (rank 32) trained on [Tinker](https://thinkingmachines.ai/tinker/). It only decides *when* to act and *what kind* of action to take. A separate agent does the slow work of answering lookups, and the interaction model decides when to bring the answer up. As you type, the model reads a live stream of your writing and, at every moment, picks exactly one action:

| Action | What it does | When |
|---|---|---|
| idle | nothing | when no other action applies |
| annotate | highlights or underlines parts of your text | after an instruction like "underline filler words" |
| lookup | hands a question to a separate agent | you want to know something findable |
| skip | drops a lookup that's no longer needed | you answered it yourself, deleted it or moved on |
| speak | tells you what the lookup found, in a sentence or two | the answer is ready and you're at a good point in time |
| backchannel | a short reaction with an emotion and an intensity | you wrote something that clearly deserves one |

The rest of this page walks through how it was built, step by step, including what went wrong.

## Step 1: A playground and a baseline

We started with a web page before any training: a text box, Live / Pause / Step controls, and a side panel showing how the untrained model scores each action at every decision.

**What we learned.** Timing broke everything. While someone keeps typing, the text changes under the model, so a decision about an old version of the text is stale. With the first setup, **about 90% of decisions were thrown away as stale**. The first decision of a session also paid a cold start of about 14 seconds. Both shaped the next step: the model needed a precise, stable picture of the typing, and the app needed to decide more cleverly about *when* to ask it anything.

## Step 2: The chunker (turning typing into a stream)

The model never sees keystrokes. The page samples the **whole text box** on a fixed clock, and the backend turns each sample into at most one event.

**The sampling clock**

| Sample | When |
|---|---|
| first sample | 350 ms after the first edit of a burst |
| while typing | every 650 ms, on a fixed beat (+350, +1000, +1650 ms, …), only if something changed |
| pause | 1.8 s after the last edit, always sent |

**Turning samples into events**

- **Whole words only.** While typing, everything after the last space is held back, so the model never sees half a word. The pause sample brings in the last word.
- **New words** become one `user` chunk, usually 1 to 6 words per sampling window (a paste is one chunk).
- **A change to the latest chunk** (a backspace, a finished word) becomes a `revised` chunk carrying the full new text of that chunk.
- **An edit further back** restarts the stream from the full current text, carrying the model's earlier actions and lookup results along so it doesn't forget what it already did.
- **A pause** adds a `paused` event. **A lookup result** adds a `tool` event. The model's own earlier actions appear as `<assistant_action>` lines where they happened.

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

## Step 3: Making data that doesn't exist

I wanted to try making my own data for this because a lot of the data online was comments, responses, etc that didn't necessarily reflect how a person would think. Thinking can be very messy, unstructured, distracted, and I wanted the model to be trained on that.

1. Scenarios describe each typing session: what the person writes, any request, and the lookup results that arrive. They came from hand-written seeds, Claude-drafted variations and, for reactions, public collections of short stories and jokes.
2. A typing simulator that is calibrated to the typing speed, amount of revisions/deletions, and pause rate/time of 19 real sessions typed by hand through the chunker. It also simulates the model's own latency, so decisions land where they would in the app.
3. Claude + subagents did the labeling.

The first dataset had **4,483 labeled points**. We trained on 2,000 interaction points plus 1,000 general chat rows (so the model keeps writing normally).

## Step 4: Training

The first model stayed idle and annotated well, but lookups, skips and speaking had too few examples (56 speak and 42 skip) and loose rules. So I rewrote the rules (look up as soon as a request is typed, skip once it's no longer needed, speak once you pause) and built about 480 new scenarios around them. Then we trained twice. The first run learned *when* to speak but only pointed at which result to show, so the reply was just the raw lookup answer. The second run writes the reply itself: one or two sentences, in your register, using only facts from the result. We checked every reply in the data for grounding (every name and number must appear in the result or your text).

**Hardest holes.** Lookups and skips became nearly perfect on held-out data (71/71 and 27/28). Two things stayed hard: **idle over-triggering** (about 20 of 100 quiet moments got a lookup or a reply) and **interrupts**, where the model should speak up mid-typing because you're writing something its result contradicts.

## Step 5: Making it fast enough to feel live

On Tinker, each decision took about **2.5 seconds**, too slow to feel like someone reading along. We merged the adapter into the base model once and served it on Modal with SGLang on two A100s, where a decision takes **a few hundred milliseconds** once warm. Lookups, which first went to a web search API, now go to the base model on Tinker, answering in one sentence or saying "not found" (failed lookups are dropped silently, matching training).

## Step 6: Teaching it to react

The extension: a live reader that reacts while you write. One new action, **backchannel**, carries an emotion (joy, sadness, anger, disgust, fear or surprise), a level, and up to 10 words of text.

**Rules we changed along the way.**

- **Levels.** Each emotion got an anchored 1–3 scale ("got $10" is 1, "did really well on a test" is 2, "landed the job" is 3). Level 1 turned out to be noise, so it became idle: the model only reacts at 2 and 3.
- **No spacing rule.** We first required a gap between reactions, then dropped it. Instead, a repeated emotion is only allowed at a higher level.
- **Only asking at the right moments.** Labels were only requested at clause or sentence ends and pauses; everything mid-clause is idle.

**Batches.** We labeled four batches. The first gave only 111 usable reactions, because most everyday text isn't reaction-worthy. The second targeted 1,000 strong texts (horror, sad stories, jokes) and gave 478, but 420 of its sessions had to be flagged for content. Two more batches topped up and balanced the emotions. The totals were **1,365 reactions and 4,223 idle points**, and we selected about 1,700 balanced points from them, with joy and fear capped at 24% each to not take up space that should be used to train other emotions.

## Issues still to address

- **Reacting too early.** The model sometimes reacts mid-sentence, before a thought is finished. This is the main target for preference training.
- **Jokes and surprise.** It often misses the punchline of a joke, and surprise is the emotion with the fewest good training examples.
- **Over-triggering.** On quiet moments it still sometimes looks something up or speaks when it should stay idle.
- **Interrupting on a contradiction.** Speaking up mid-typing when you write something a lookup result contradicts is still unreliable.

## Next

DPO on the moments the model still gets wrong, especially reacting before you've finished a thought, followed by the final evaluation.
