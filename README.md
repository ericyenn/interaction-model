# Teaching a small model when to speak

Most writing assistants wait for you to ask. You type, you stop, you press a button, and an answer appears.
This project explores the opposite: a model that sits beside you while you write, stays quiet most of the time,
and acts on its own when the moment is right. It looks something up when you wonder about it out loud,
annotates your writing when you ask, and reacts ("oh, I'm so sorry") when you write something that deserves a
reaction.

The hard part isn't generating text. It's **timing**. The model has to decide many times a minute whether
*this* moment is the one to act, and most of the time the right answer is to do nothing.

## What it does

As you type, the model watches a live stream of your writing (new words, revisions, pauses, lookup results and
its own earlier actions) and, at every moment, picks exactly one action:

| Action | What it does | When |
|---|---|---|
| idle | nothing | almost always |
| annotate | highlights or underlines parts of your text | after an instruction like "underline filler words" |
| lookup | sends a question to a separate agent to find the answer | you want to know something findable |
| skip | drops a lookup that's no longer needed | you answered it yourself, deleted it or moved on |
| speak | tells you what the lookup found, in a sentence or two | the answer is ready and you've paused |
| backchannel | a short reaction with an emotion and an intensity | you wrote something that clearly deserves one |

What the model says appears in a box above where you type, one thing at a time: each new thing it says
replaces the one before.

## How we went about it

**Two models, two jobs.** The interaction model only decides *when* to act and *what kind* of action to take.
It's `Qwen/Qwen3.6-35B-A3B` with a LoRA adapter trained on [Tinker](https://thinkingmachines.ai/tinker/). It's
called constantly, so it has to be quick and comfortable staying idle. A separate agent does the slow work of
answering lookups, and the interaction model decides when to bring the answer up.

**Watching, not listening for keystrokes.** The page samples the whole text box on a fixed clock, like a person
glancing over your shoulder: shortly after you start typing, regularly while you type, and once after you stop.
The backend turns those samples into the event stream the model reads.

**Making the data.** There's no dataset of "the right moment to interrupt someone", so we built one:

1. **Scenarios** describe typing sessions: what the person writes, any request or instruction, and the lookup
   results that will arrive. For reactions, the texts come from public collections of short personal stories,
   jokes and two-sentence horror.
2. **A typing simulator** writes each scenario the way a person would, with pauses, typos and revisions,
   calibrated against real typing traces.
3. **Claude labels** the interesting moments, reading only the rules and the stream, never the scenario. Every
   label is checked automatically, for example that it never speaks while a thought is still being typed.

**Training in stages.** Each checkpoint builds on the last: first idle, annotations and lookups; then speaking
in its own words; then reactions. Reactions took the most care. Each emotion got its own intensity scale ("got
$10" is mild, "did really well on a test" is clear, "landed the job" is strong), and the model only reacts to the
clear and strong moments. When more than one emotion fits, a fixed priority order decides.

**Fixing the labels, not adding data.** The first reaction model seemed to pick the wrong emotion often, but
most of its "errors" turned out to be ambiguous labels. Is a cockroach in your apartment fear or disgust? Is
"my wife cheated" sadness or anger? So instead of collecting more data, we wrote clearer rules for these
cases, relabeled the data, filled the gaps, and scored each example against every emotion a reasonable person
might pick.

**Next:** preference training (DPO) to sharpen the timing, especially to keep the model from reacting before
you've finished a thought.
