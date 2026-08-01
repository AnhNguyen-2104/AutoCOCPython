# Fast Spell Batch and Opponent Retry Design

## Goal

Make Main Village deployment faster without losing fail-closed input safety, ensure every available spell is deployed, and avoid rejecting an opponent after only one unreadable loot frame.

## Confirmed Problems

- The current spell loop detects one active card, casts one spell, and captures again. A transient selected-card animation can therefore produce two empty scans even though the card later returns with remaining quantity (the reported Freeze card still showed `x4`).
- The executor does not read the `xN` quantity displayed above a spell card, so it cannot cast a selected spell as one batch.
- Every spell cast pays the global input delay plus a new screenshot and template scan, which makes spell deployment take roughly two seconds per cast in the reported run.
- Opponent loot is evaluated from one observation. An unreadable frame is skipped without one stabilizing retry.

## Selected Behavior

### Spell quantity and batching

The executor receives a read-only digit reader through dependency injection. For an active spell detection it reads the quantity badge immediately above the card, using the existing digit templates imported from the sample tool.

- Try a two-digit quantity region first, then the one-digit region.
- Accept only a positive quantity no greater than the existing spell safety limit.
- When the quantity is readable, select the card once and cast exactly that many times, cycling through the configured target points for its family.
- Use a 60 ms interval inside the batch.
- Wait 500 ms after the batch, then capture and scan the bar again.
- If the quantity is unreadable, fall back to the existing one-cast-and-rescan path instead of guessing.
- Retain the maximum total spell-drop limit and two consecutive empty confirmations.
- A generation rejection or cancellation stops further input immediately.

### Deployment pacing

Reduce the general deployment input interval from 120 ms to 80 ms. This applies to troops, siege machines, heroes, and ordinary prepared deployment taps. The dedicated spell batch uses 60 ms because all targets and the card center were validated from the same confirmed battle frame.

### Opponent loot retry

When an opponent scene is trusted but its loot is unreadable:

1. Publish a retry activity event.
2. Wait 500 ms.
3. Capture and recognize the same opponent once more.
4. Evaluate thresholds from the second observation if it is still a trusted opponent scene.
5. If it remains unreadable, skip normally. Never reuse loot from the previous opponent.

Readable first observations are not delayed.

## Components

- `DeploymentExecutor`: quantity ROI geometry, batch casting, batch pacing, existing spell safety gates.
- `ResourceDigitReader`: reused through its existing `read_roi` API; opponent OCR behavior remains unchanged.
- Runtime composition: supplies the existing digit reader to the deployment executor.
- `MainVillageEngine`: performs the one-time unreadable-opponent retry.
- Activity log: renders the retry event in Vietnamese.

## Error Handling and Safety

- Invalid, ambiguous, out-of-bounds, zero, or excessive spell quantities activate the single-cast fallback.
- All batch target coordinates are validated before the first spell input.
- Batch taps remain generation-bound and cancellation-aware.
- A second opponent observation that is no longer a trusted opponent scene causes the existing safety stop; it is not combined with old loot.
- No opponent value is cached across a Next transition.

## Tests

- Reproduce an `x4` Freeze badge and verify one card selection followed by four target casts before the next capture.
- Verify two-digit quantity parsing and one-digit fallback.
- Verify unreadable quantity uses one-cast fallback.
- Verify 500 ms between spell batches and no screenshot between casts in one batch.
- Verify cancellation/generation rejection stops a batch.
- Verify maximum total spell-drop enforcement still applies.
- Verify unreadable opponent loot is captured a second time after 500 ms.
- Verify readable second loot is evaluated and unreadable second loot is skipped.
- Verify readable first loot adds no retry delay.
- Run the complete test, Ruff, and mypy suites before merge.

## Acceptance Criteria

- The reported Freeze `x4` case produces four casts from one selection and leaves no active Freeze card after the confirmation scan.
- Logs show only one loot reread for an unreadable opponent.
- No previous-opponent resource value can be accepted after Next.
- General deployment and spell batching use 80 ms and 60 ms input intervals respectively; spell types are separated by a 500 ms confirmation delay.
