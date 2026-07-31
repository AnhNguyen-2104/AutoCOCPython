# Opponent Transition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent a stale opponent frame from being mistaken for the next match after tapping `Next`.

**Architecture:** Extend the Main Village port contract with a cancellation-aware scene-departure wait. The engine invokes it after a successful skip and before waiting for the next confirmed opponent.

**Tech Stack:** Python 3.12, pytest, existing `MainVillageEngine`, `MainVillageDevicePort`, and screenshot vision types.

## Global Constraints

- Do not use a blind fixed sleep as the transition condition.
- Do not weaken the existing scene-confidence gate.
- Do not issue another input action until a trusted departure from `MainScene.OPPONENT` has been observed.
- Preserve cancellation checkpoints and bounded timeouts.
- Do not change loot thresholds, deployment behavior, or unrelated UI code.

---

### Task 1: Require opponent departure before accepting the next match

**Files:**
- Modify: `src/autococ/main_village/engine.py`
- Modify: `src/autococ/main_village/port.py`
- Test: `tests/main_village/test_engine.py`
- Test: `tests/main_village/test_port.py`

**Interfaces:**
- Produces: `MainVillagePort.wait_for_scene_departure(token, scene, *, timeout_s) -> MainObservation`
- Consumes: `MainVillageDevicePort.observe`, `_is_trusted`, `POLL_INTERVAL_S`, and the existing `CancellationToken`

- [ ] **Step 1: Write failing engine and port regression tests**

```python
def test_skip_waits_for_opponent_departure_before_requesting_next_opponent() -> None:
    # Queue: rejected opponent, transition, accepted opponent, result, home.
    # Assert wait_departure occurs after skip_opponent and before wait:opponent.


def test_wait_for_scene_departure_ignores_stale_scene_until_trusted_transition() -> None:
    # Queue stale OPPONENT then trusted BATTLE.
    # Assert the transition observation is returned and one polling wait occurs.
```

- [ ] **Step 2: Run the regressions and verify RED**

Run:

```powershell
uv run pytest tests/main_village/test_engine.py::test_skip_waits_for_opponent_departure_before_requesting_next_opponent tests/main_village/test_port.py::test_wait_for_scene_departure_ignores_stale_scene_until_trusted_transition -q
```

Expected: FAIL because the engine does not request departure and the device port has no departure-wait method.

- [ ] **Step 3: Implement the minimal departure wait**

```python
def wait_for_scene_departure(
    self,
    token: CancellationToken,
    scene: MainScene,
    *,
    timeout_s: float,
    interval_s: float = POLL_INTERVAL_S,
) -> MainObservation:
    # Validate timeout and interval as existing wait methods do.
    # Observe until a trusted scene differs from `scene`.
    # Wait through the token between observations and fail with a bounded timeout.
```

Add the method to `MainVillagePort`, call it immediately after
`skip_opponent`, and then continue with the existing wait for
`MainScene.OPPONENT`.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```powershell
uv run pytest tests/main_village/test_engine.py tests/main_village/test_port.py -q
```

Expected: all Main Village engine and port tests pass.

- [ ] **Step 5: Run project verification and commit**

Run:

```powershell
uv run pytest -q
uv run ruff check .
uv run mypy --strict src
uv lock --check
uv build
```

Expected: all commands exit successfully with no new failures.

Commit:

```powershell
git add docs/superpowers/specs/2026-07-31-opponent-transition-design.md docs/superpowers/plans/2026-07-31-opponent-transition.md src/autococ/main_village/engine.py src/autococ/main_village/port.py tests/main_village/test_engine.py tests/main_village/test_port.py
git commit -m "fix: wait for opponent transition after skip"
```
