# Interaction playground: implementation report

Completed locally on `codex/interaction-playground`, November 13, 2026. Nothing has been pushed or merged.

## Verified

- Backend: 29 tests passing.
- Frontend: 6 tests passing.
- Browser: 7 scenarios passing, including prompt cancellation during Step and restored marks/undo suppression.
- TypeScript/Vite production build and `git diff --check`: passing.
- Local frontend and backend endpoints: HTTP 200.
- Independent review completed; every Critical/Important finding received a reproducing failing test and a fix. No deferred minor findings remain.

Automated checks use fixtures, temporary databases, and mocked external transports and make no paid calls. Separate live Qwen checks subsequently verified token boundaries, six-action scores, valid parameters, and an executed browser underline (see below). General model quality, invoiced billing, and Brave evidence quality have not been established.

## Implementation decisions

- Reused the current checkout on a feature branch rather than creating another worktree. This follows the desktop preference; unrelated future checkout edits would not have filesystem isolation.
- Recorded progress in an equivalent local ledger because the remote skill's helper scripts were not installed. The implementation and this report preserve the durable outcome; helper formatting differs.
- Retained Tinker spending reservations as conservative estimates rather than invoice-confirmed costs. The visible allowance may therefore overestimate actual charges.
- Validated known deletion targets and required extractive evidence for fact cards. Unusual removal instructions can be blocked; snippets are evidence excerpts, not full-article verification.
- Treated access beyond the newest 100 decisions as required functionality and added pagination. The extra Load older control is the only additional interface cost.
- Left real provider behavior explicitly unverified rather than treating fixture checks as model evaluation. The first credentialed run may uncover service-specific issues.

## Review fixes

Added the missing Jinja chat-template dependency; constrained removal semantics; kept prompt changes and Pause responsive during Step; capped/deduplicated search attempts; rejected stale pending results; added provider deadlines with uncertain-billing quarantine; restored editor marks and undo suppression; normalized recording imports; implemented event-based replay; and made all decision history accessible.

The provider SDK can keep resubmitting the same logical request internally despite application-level timeout. The app preserves its cost reservation and stops subsequent calls on that transport; it does not claim provider-side cancellation or establish duplicate charges.

## Try it

Open [the local playground](http://127.0.0.1:5173/) in fixture mode. See [README](../../README.md) for setup, local keys, the bounded Tinker probe, and search configuration. Pet, voice, browser/desktop control, training, and the friend's checkpoint remain deferred.

## Initial live connection attempt (before billing was enabled)

The local API credential is configured in ignored `.env` (value never included in source or this report). The real public Qwen tokenizer and chat template verified all six action-label boundaries. Tinker's authenticated capabilities endpoint returned HTTP 402: access is blocked until organization billing is enabled. No inference was completed; the application ledger remains at zero.

Removed an unsupported ServiceClient argument and added a non-billable access preflight plus an application deadline around initialization. Regression tests cover constructor compatibility and billing failure before sampler creation. Backend suite: 31 passing. The SDK may still have internal initialization retries; waiting diagnostic processes were terminated. Enable billing before attempting the capped live probe again.


## Live Qwen connection verified

After billing was enabled, native Tinker access succeeded. Real scoring exposed a server requirement for sparse CSR target cells (dense negative sentinels are rejected). The corrected request returned all six action log probabilities. A separate parameter-only chat fixed the base model returning another numeric action label instead of a JSON object. JSON values that are not objects now fail clearly.

A bounded probe produced real scores and a valid action object. In the actual webpage, Qwen chose `mark` for a document containing “um”, returned the correct span, and the editor executed the underline. The inspector showed real six-action probabilities (mark approximately 65.4%). A separate longer example chose `mark` but supplied an invalid span; the executor blocked it rather than guessing. Connection success does not establish general span accuracy or prove that fine-tuning has occurred.

A fresh focused review of the connection fixes found no material issues. All connection-test reservations stayed below $0.01, inside the authorized $0.05 probe allowance. Actual invoiced charges may be lower than the conservative ledger estimate. Search still requires separate Brave setup. Dataset generation and model training have not started.

Latest regression verification: 34 backend tests, 6 frontend tests, 7 fixture browser scenarios, and the production build passed. Connection-test reservations total $0.00291933; this is an upper-bound estimate rather than an invoice.
