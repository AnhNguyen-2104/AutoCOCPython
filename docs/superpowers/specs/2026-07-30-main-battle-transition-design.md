# Main Village Opponent-to-Battle Transition Design

## Problem

Main Village matchmaking can accept an opponent near the end of the scouting
countdown. The engine then asks `MainVillageDevicePort.deploy()` for a fresh
frame. If Clash of Clans has automatically advanced from the scouting screen
to the active battle screen, vision correctly reports `MainScene.BATTLE`, but
the port currently requires exactly `MainScene.OPPONENT` and raises
`SafetyStop("Expected confirmed opponent scene")`.

The user-provided active-battle screenshot was classified by the production
vision stack as `MainScene.BATTLE` with confidence `0.978`. This confirms that
the failure is the deployment precondition, not scene recognition.

## Chosen Design

Keep the fresh capture before deployment. Treat both trusted
`MainScene.OPPONENT` and trusted `MainScene.BATTLE` as valid deployment entry
states:

- `OPPONENT` supports deployment before the scouting countdown expires.
- `BATTLE` supports deployment after Clash of Clans automatically advances the
  already accepted opponent into the active battle.

Resource thresholds remain evaluated only from the earlier trusted
`OPPONENT` observation. A `BATTLE` observation cannot independently authorize
an opponent; it is accepted only inside the immediate deployment transition
after the engine has already published `opponent_accepted`.

All other scenes, unknown observations, low-confidence observations, and
undecodable frames remain fail-closed with zero deployment input.

## Rejected Alternatives

### Reuse the stale opponent frame

This avoids the race but weakens the safety boundary: troop icons and the
screen layout may have changed after the accepted observation. Deployment must
continue to use a fresh frame.

### Add timing sleeps, retries, or force deployment before the countdown

Timing behavior varies by emulator and machine load. A retry or fixed delay
would not remove the race and could issue input after an unrelated transition.

## Code Boundary

Only the Main Village deployment precondition changes:

- `src/autococ/main_village/port.py`
- `tests/main_village/test_port.py`
- `tests/integration/test_main_village_offline.py`

The engine state machine, vision thresholds, resource policy, deployment
programs, Builder Base, walls, Clan Games, and ADB authorization remain
unchanged.

## Safety Invariants

- No live ADB input is used during implementation or verification.
- Deployment always uses a fresh decoded screenshot.
- The fresh observation must be trusted at the configured scene threshold.
- Only `OPPONENT` or `BATTLE` may enter the deployment executor.
- Resource acceptance must occur from a prior trusted `OPPONENT`.
- No fixed coordinates, Back recovery, retries, or gem interaction are added.

## Test Design

1. Add a failing port test proving a trusted fresh `BATTLE` frame executes the
   validated deployment program.
2. Keep the existing trusted `OPPONENT` deployment test as the pre-countdown
   path.
3. Add or strengthen zero-input cases for `HOME`, `UNKNOWN`, and
   low-confidence `BATTLE`.
4. Add an offline engine/port replay:
   `OPPONENT accepted -> fresh BATTLE -> deployment`, proving resource
   acceptance precedes the transition and the executor receives the fresh
   battle frame.
5. Run the focused Main Village and integration suites, then the full project
   suite, Ruff, strict mypy, lock validation, packaging, and diff checks.
