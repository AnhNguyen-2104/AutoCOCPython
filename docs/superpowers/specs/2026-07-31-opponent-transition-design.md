# Opponent Transition Design

## Problem

After tapping `Next`, the Main Village engine immediately accepts the still-visible
opponent screen as if it were the next opponent. A second skip then runs while the
game is transitioning, when `End Battle` is visible but `Next` is temporarily absent,
and the safety gate raises `Expected confirmed opponent scene`.

## Design

Add a scene-departure wait to the Main Village port. After `skip_opponent` taps the
confirmed `Next` center, the engine must wait until a trusted observation is no longer
`MainScene.OPPONENT`. Only then may it use the existing opponent wait to accept the
next confirmed opponent.

The departure wait remains screenshot-driven and cancellation-aware. It uses the
existing polling interval, confidence gate, and timeout validation. It does not add a
blind sleep, weaken scene confirmation, retry unsafe input, or change resource
threshold behavior.

## Testing

- Engine regression: a stale opponent frame followed by a trusted transition frame
  must be consumed before the next opponent is evaluated.
- Port regression: stale opponent observations must be ignored until a trusted
  non-opponent transition is observed.
- Existing Main Village engine and port tests must remain green.
