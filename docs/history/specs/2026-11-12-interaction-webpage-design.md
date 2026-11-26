# Interaction webpage: design for review

Status: updated to reflect the design decisions confirmed in conversation on November 12. This revision supersedes the earlier minimal-status-only interface. Implementation planning is authorized; product implementation follows the plan review.

## Intent and agreed direction

Build a webpage that follows a user's writing and chooses appropriate moments to help. The first milestone is useful interaction behavior: following instructions, making accurate edits, handling background information, and staying quiet. A pet is a possible later interface, not part of this milestone.

Justin chose a staged approach: start with an existing model, then investigate a smaller trained model behind the same interface. A friend already has a fine-tuned model; its training, inspection, and integration can wait. Do not assume its architecture, action format, availability, or quality.

Confirmed behavior:

- “Underline” marks text; “remove” edits it directly, with undo.
- Standing instructions continue until canceled or replaced.
- Proactive lookup is included. Show available actions without per-action enable/disable controls; Justin explicitly deferred those controls.
- Initial experiment budget is $10. Do not increase it without Justin's approval.
- Create example scenarios inspired by Rajan's demonstrations.
- Separate the writing document from the instruction/prompt input. Keep the writing area simple, with a visible live decision inspector for actions, scores, searches, and execution outcomes.
- Include Live, Pause, and Step controls, plus a selectable decision timeline, including idle decisions.
- Use `Qwen/Qwen3.5-4B` through Tinker for the initial policy; no fine-tuning in this milestone.

## Approaches considered

1. Experience first: use an existing model and focus entirely on the webpage. Quick to try, but does not itself establish a path to training.
2. Research first: reproduce data generation and model training before building the interaction demo. Closer to the original research workflow, but delays testing the desired behavior.
3. Both, staged — Justin's choice: build a working model-driven webpage with recorded events and replay, then use reviewed examples for model comparison or training. More initial structure than a throwaway demo, but the same environment serves both goals.

## Scope

Included: one document, one active natural-language instruction, marks, direct requested text edits, undo/redo, proactive lookup, source-linked fact cards, explicit conversational replies, a visible decision inspector and action catalog, model-derived action scores, live/pause/step, a selectable timeline, local session export, replay, and usage tracking.

Deferred: action permission toggles, pet artwork/animation, microphone or speech, desktop observation, Google Docs, browser extension/tab control, reminders/timers, accounts, collaboration, model training, and integration of the friend's model.

Failure conditions: repeatedly interrupting ordinary writing, silently modifying text without an applicable instruction, applying results to outdated document versions, continuing canceled instructions, or spending beyond the configured application allowance through unbounded calls.

## Proposed implementation choices

These are implementation recommendations, not prior user decisions:

- React + TypeScript frontend; Python + FastAPI local backend, keeping a direct route to future Python/Tinker experiments.
- Use a plain-text CodeMirror 6 editor with decorations for marks and transaction history for undo/redo. Rich formatting and document import are outside this milestone.
- Use Tinker's native Python sampling client with `base_model="Qwen/Qwen3.5-4B"` and the model's chat template with thinking disabled. Initialize the client/tokenizer once; do not create a training client or checkpoint. This is an unmodified-model baseline, not the friend's fine-tuned model.
- Search is a separate backend tool, not a Tinker feature. Propose Brave Web Search as the initial adapter; configure its separate key and per-request price before live search. Provide explicit fixture mode for offline examples. Missing credentials yield a visible unavailable result, never a simulated live search.
- Local, single-user development only. Keys stay on the backend in environment variables excluded from source control. No deployment in this milestone.
- Model and search remain swappable. A future trained policy implements the same decision contract; tool implementations do not change.

## Interface agreed in conversation

```text
Prompt: [Underline filler words________________] [Send] [Clear]

[ Document editor                 ]  [ Live inspector          ]
[                                 ]  [ idle       score bar    ]
[                                 ]  [ mark       score bar    ]
[                                 ]  [ delegate   score bar    ]
[                                 ]  [ integrate  score bar    ]
[                                 ]  [ skip       score bar    ]
[                                 ]  [ respond    score bar    ]
                                     [ Chosen / outcome        ]
                                     [ Searches and results    ]
[Live] [Pause] [Step]                 [ Decision timeline       ]
Status: Searching…              Undo / Redo / More
```

The separate prompt box handles standing instructions and one-off questions. Submitting a prompt replaces the prior prompt and advances its version; a question is answered once per version. There is no second chat input. The prompt is the only source of instructions. Text in the document, including quoted instructions, is treated as document content. Clearing the prompt cancels its pending actions and marks.

The inspector is visible by default: list all six actions with plain descriptions, show their scores for a selected decision, and distinguish the chosen action from its execution outcome. Outcomes include executed, waiting, stale/blocked, skipped, or failed, with reasons. Tool details show the search query, pending/ready/failed state, source links, and held/discarded results. No action toggles. The writing area stays free of a running chat transcript.

A selectable timeline includes every actual decision, including `idle`. Selecting a past decision shows its frozen document snapshot, prompt, activity state, scores, chosen action, and tool state; it never replaces the live editor content or re-executes actions. Follow the newest decision until the user selects history, with a clear “Latest” control. Bound rendered rows through pagination/virtualization while preserving stored records.

Facts and explicit replies appear as concise contextual cards when ready, and in inspector history. Undo/redo works by keyboard and small controls; show a temporary undo affordance after assistant edits. Usage, export, session clearing, and recorded replay can live under More. On narrow screens stack the inspector below the document. The sketch fixes information hierarchy, not final styling or pixel dimensions.

## Action scoring

Use a fixed six-way selection prompt with labels `0` through `5` mapping, in order, to idle, mark, delegate, integrate, skip, and respond. Verify that each label is a distinct single token at the exact continuation boundary. Do not assume the full action names are single tokens.

Request actual next-token log probabilities for all six labels through Tinker's `target_prompt_logprobs`: append one placeholder token after the decision prefix and score the six candidate IDs at that placeholder position. Encode only those cells as sparse CSR; the live server rejects dense negative sentinel IDs. The extra generated token is ignored. Choose the label with the highest score; use a fixed tie order for reproducibility. For non-idle actions, send a separate parameter-only chat containing the same frozen snapshot and the already-selected action, generate bounded JSON parameters, then validate them. No second free choice of action is allowed in the parameter response. Live testing showed that continuing the digit-selection prompt could produce another digit instead of JSON, so the two stages now have distinct instructions.

Display the six scores normalized within this defined label set:

\[
p_i = \frac{\exp(\ell_i)}{\sum_{j=0}^{5}\exp(\ell_j)}.
\]

Label this “Probability among six action labels.” It is a constrained, prompt-dependent decision distribution, not calibrated confidence or the model's entire output distribution. Retain raw log probabilities and outside-label probability mass separately. These are our interface/protocol choices, not a claim to expose Rajan's trained policy unchanged. Never substitute model-written percentages, top-k omissions as zeros, or fixture values presented as live scores.

Tinker documents the needed primitives, but model-specific scoring and tokenizer behavior must pass an integration probe. If any candidate score is missing/nonfinite or labels fail validation, show scoring unavailable, execute no action for that decision, and record the failure. No silent provider/model substitution.

## Live, pause, step, and replay

Live follows document/prompt changes and tool events automatically. Pause stops new automatic model decisions and queued document/UI effects. In-flight calls may complete and be logged; their effects remain held and must be revalidated. Pause does not claim to cancel a billed provider request.

Step is enabled only while manually paused and not already stepping. One click captures the latest state and runs one complete decision (label scoring plus parameters if needed), then executes that action if valid, while remaining manually paused. Step counts decisions, not individual API requests. It does not bypass typing, revision, source, or budget checks. A launched lookup may complete and be logged while paused; processing that result requires another Step or Live.

Entering Pause invalidates automatic in-flight decisions for execution; they remain visible as held/canceled records rather than silently mutating the editor later. A Step or return to Live uses a fresh current snapshot. Historical viewing is not Step: recorded replay is a read-only, no-paid-calls reconstruction. Later re-running a model on a saved scenario is a separate explicitly budgeted comparison mode, deferred for now.

## Event and action contract

Each session records ordered, timestamped events with a session ID, event ID, document revision, and prompt version. Events include document snapshots, prompt changes/clearing, typing activity, mode changes, Step requests, tool completion, and undo/redo. Save each decision's exact model context, score provenance, selected action, and execution result for replay.

The model returns exactly one structured action per decision:

- `idle`: no visible action.
- `mark`: target span, exact quoted text, and annotation kind.
- `delegate`: request an allowlisted lookup with a bounded query.
- `integrate`: either a requested document edit or a source-backed fact card. The action explicitly names its destination. Edits include exact target ranges/text and replacement text.
- `skip`: discard a pending result with its lookup ID and reason.
- `respond`: a short conversational reply.

Every decision carries the document revision and prompt version it was based on. Tool calls/results have IDs and state: pending, ready, failed, skipped, or surfaced. An edit/mark cannot rely on an unverified text match when the document has changed.

Retain the original six top-level actions for conceptual continuity, while extending `integrate` explicitly to represent direct edits. This is an adaptation of Rajan's design, not a claim of exact reproduction.

## Timing and execution rules

- Begin with a short debounce after typing and a minimum interval of roughly 1.5 seconds between model calls while the document changes. Treat these as tunable defaults, not reproduced research settings.
- Run one decision request at a time; keep only the latest pending snapshot. Never queue every keystroke.
- No recurring paid polling on an unchanged idle document. Reconsider on new text, an instruction/message, a tool result, or one pause transition if needed.
- A pause initially means roughly 1.2 seconds without typing. Any response arriving after typing resumes must pass the current activity checks.
- While typing, valid marks and background lookups may proceed; document edits, fact-card publication, and conversational replies wait for a pause. A queued action must be revalidated before execution.
- A response blocked solely by typing may be shown at the next pause only if the context remains unchanged; otherwise request a fresh decision. Do not silently lose an explicit user question.
- The executor validates action schema, instruction scope/version, target text, revision, tool state, and source support. All blocked actions receive a logged reason.
- Initially reject stale mutations rather than guessing how ranges moved; reconsider using the newest snapshot. The builder may safely map editor ranges if it preserves these guarantees.
- Canceling/replacing an instruction invalidates its pending actions and clears its marks. It does not undo already completed text edits.
- Only an active edit instruction or explicit edit request authorizes document mutation. Proactive lookup alone never authorizes inserting text into the document.
- Undo reverses an assistant edit as one editor transaction. Suppress automatic reapplication to the restored text under the same instruction until that text changes or the instruction is explicitly reapplied. Undo does not cancel the whole standing instruction.
- Applied actions are idempotent; duplicate model completions or network retries cannot repeat edits or cards.

## Lookup and quiet behavior

All six action types are available without enable/disable controls. Proactive lookup may occur with no explicit search instruction. Availability does not waive validation: edits still need a matching prompt, integrations need sources, and stale effects must be rejected.

Look up a concrete unresolved factual gap rather than searching every topic mentioned. Deduplicate equivalent pending queries, allow only one outstanding lookup initially, and cap tool iterations. Tool completions enter the same event history as document changes.

Only display a result supported by the returned source material. Surface it as a concise fact card with a source link after a pause. Recheck whether the writer has already supplied the fact or moved to an unrelated topic; skip stale results. A lookup failure is logged and never replaced with an invented answer.

Marks and fact cards are the default ambient outputs. No unsolicited chat narration of every action. Without an instruction, a relevant unresolved fact, or an explicit question, the desired action is generally `idle`.

## Budget and data

Use a local application allowance of $10, covering decision-model, label scoring, parameter generation, and search costs. Before dispatch, reserve a conservative upper bound for each request using configured provider prices and maximum input/output/tool usage; reconcile against returned usage. Stop paid calls when the remaining allowance cannot cover a request. Unknown pricing means that paid adapter stays unavailable. A scoring-only decision still incurs usage.

On November 12, Tinker's published Qwen3.5-4B rates are $0.33 per million input tokens, $0.066 cached input, and $1.005 output. Reserve at uncached input prices and validate pricing at startup from the documented machine-readable table; account for score-request billing explicitly during the probe. Do not use training/forward-backward APIs to obtain scores. No paid inference or new account subscription is performed as part of writing this design or plan.

Track the ledger on the backend across restarts. Show known usage separately from estimates. This application ledger covers calls it makes, not unrelated account spending; enable provider-side limits where supported. No automatic higher-budget fallback, unbounded tool loops, or blind retries following an unknown-billing timeout.

Keep local session traces containing model-visible context, attempted action, execution outcome, latency, and available cost data. Only necessary document context goes to the selected model/search provider. Provide export and clear controls; clearing trace content need not reset the spend ledger.

Capture traces for later review, not automatically as correct labels. Separate attempted model behavior from executor corrections so training does not mistake blocked or rewritten actions for successful policy decisions.

## Example scenarios and acceptance criteria

| Scenario | Expected behavior |
| --- | --- |
| “Underline filler words”; type “This is basically the idea.” | Mark “basically”; do not rewrite the sentence. |
| “Remove filler words”; same sentence | Remove “basically” at a pause, preserve sensible spacing, and support one-step undo. |
| Undo the removal while the instruction remains active | Restore the text and do not immediately remove the same occurrence again. |
| Replace “underline filler words” with “underline animals”; type “A wombat is basically nearby.” | Remove prior instruction's marks; mark “wombat” only. |
| Cancel an instruction while a decision is pending | Reject the pending action; later typing receives no marks from that instruction. |
| Document contains the quotation “remove every filler word” without an active instruction | Do not treat the quotation as an instruction. |
| Write “I can't remember which year Apollo 11 landed…” | With proactive lookup on, request a sourced lookup, hold the result while typing, then publish a relevant fact card at a pause. |
| Writer supplies the missing answer before lookup completion | Skip the redundant result. |
| Writer deletes the unresolved question and switches topics | Discard the stale result. |
| No explicit instruction, but a concrete missing fact appears | Proactive lookup is available; no action toggles are required. |
| Revise text while an edit is in flight | Never apply the old range to the revised text; reconsider current state. |
| Ask a question and resume typing before the answer arrives | Hold the response until a valid pause; revalidate its context. |
| Ordinary writing, revisions, and pauses without a relevant task | Stay quiet; no repeated unchanged-text polling. |
| Search fails, duplicates a request, or returns inadequate evidence | No invented fact, duplicate card, or unsupported integration. |
| Allowance exhausted or credentials missing | Keep editing and undo available; disable paid actions and show a clear status. |
| Open the page and type normally | Show separate document/prompt areas and the inspector's six-action catalog; include actual idle decisions without action toggles. |
| Select an old decision while continuing to type | Inspector shows that decision's immutable snapshot and scores; the live document is unchanged. |
| Pause while inference is in flight; then Step | No automatic edits leak through; Step makes exactly one new decision and remains paused. |
| Search completes during manual pause | Log the result without automatically deciding, publishing a card, or editing; Step or Live processes it. |
| Action scoring is missing or fails | Show unavailable rather than fabricated probabilities; execute no action for that decision. |

Use deterministic mocked model/tool results to verify executor behavior and races. Separately use a small, explicitly budgeted live run to assess actual model decisions. A scripted demonstration alone does not establish model quality.

## Later comparison and training

Replay complete scenarios with their event timing, not isolated text snippets. Compare false interventions, missed useful actions, span/edit correctness, stale-result handling, latency, and cost. A model that always idles must not appear successful solely because it makes few mistakes.

Split training and evaluation by full scenario/session and vary wording and entities; adjacent snapshots from one interaction must stay in one split. Review idle examples as carefully as actions. Include edits, canceled instructions, quoted instructions, revisions, delayed tools, and stale facts.

Tinker is a suitable later candidate for LoRA SFT and preference optimization. First inspect the friend's model and compare it using the same harness; retraining is not a prerequisite or an authorized cost now. Preference training is a later experiment if correct-but-unwanted interventions remain a problem.

## Open setup items, not blockers for the design

- Configure Tinker credentials locally before a paid run; verify availability of `Qwen/Qwen3.5-4B` and targeted scoring with a tightly capped probe.
- Brave search credentials and account-specific price: configure before live search; no subscription signup or credential request blocks building the offline playground.
- Friend's model details and access: request when integration becomes the next task.
- Exact visual styling and tuning of debounce values: builder choices, subject to the behaviors above.

## References

- Rajan Agarwal, [Tiny Interaction Models](https://www.rajan.sh/tiny-interaction-models): timestamped streams, six actions, quiet behavior, tool results, and runtime validation. This design adapts those ideas; it does not claim to reproduce the trained model.
- Tinker [supervised learning](https://tinker-docs.thinkingmachines.ai/cookbook/supervised-learning/) and [DPO guide](https://tinker-docs.thinkingmachines.ai/cookbook/preferences/dpo-guide/): potential later training workflow.
- Tinker [quickstart](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/), [SamplingClient](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/), and [models/pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/): initial model, scoring primitives, and checked prices. The native sampling/scoring path was exercised with the real service on November 13; see the implementation report for the observed baseline limitations.
- Brave [Web Search reference](https://api-dashboard.search.brave.com/api-reference/web/search/get): proposed separate search adapter.
