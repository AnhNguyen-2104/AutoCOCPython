# Main Village Battle Transition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow validated Main Village deployment to continue when Clash of
Clans automatically changes the accepted opponent screen into an active battle
before the deployment port's fresh capture.

**Architecture:** Preserve the fresh deployment capture and the existing
resource-policy decision. Widen only the deployment scene precondition from one
trusted scene (`OPPONENT`) to two trusted scenes (`OPPONENT` or `BATTLE`);
everything else remains fail-closed.

**Tech Stack:** Python 3.12, OpenCV, Pydantic, pytest, Ruff, mypy.

## Global Constraints

- Do not send ADB input or interact with live MuMu during implementation, tests, or review.
- Deployment must continue to use a fresh decoded screenshot.
- The fresh observation must pass the existing `min_scene_confidence` trust gate.
- Only `MainScene.OPPONENT` or `MainScene.BATTLE` may enter the deployment executor.
- Resource thresholds must still be accepted from a prior trusted `MainScene.OPPONENT`.
- `HOME`, `UNKNOWN`, low-confidence observations, and undecodable frames must cause zero deployment input.
- Do not add fixed coordinates, generic Back recovery, sleeps, retries, or gem interaction.
- Preserve the Main Village engine flow, vision thresholds, deployment programs, Builder Base, walls, Clan Games, and ADB session authorization.

---

### Task 1: Accept the trusted automatic battle transition at deployment

**Files:**
- Modify: `src/autococ/main_village/port.py`
- Test: `tests/main_village/test_port.py`
- Test: `tests/integration/test_main_village_offline.py`

**Interfaces:**
- Consumes: `MainObservation.scene`, `MainObservation.scene_confidence`, and the existing `MainVillageDevicePort._is_trusted(...)` gate.
- Preserves: `MainVillageDevicePort.deploy(token: CancellationToken) -> None`.
- Produces: deployment from a fresh trusted `OPPONENT` or `BATTLE` frame only.

- [ ] **Step 1: Write the failing trusted-BATTLE port test**

Add a separate test beside
`test_accepted_opponent_loads_explicit_direction_and_executes_validated_program`:

```python
def test_active_battle_loads_explicit_direction_and_executes_validated_program() -> None:
    png = frame(55)
    port, session, catalog, executor = port_for(
        [(png, observation(MainScene.BATTLE))]
    )

    port.deploy(FakeToken())

    assert session.taps == []
    assert catalog.builtin_calls == [("electro_dragon", Direction.TOP_RIGHT)]
    assert executor.calls == [(program(), (160, 90))]
```

Add a zero-input low-confidence case:

```python
def test_low_confidence_active_battle_causes_zero_deployment_input() -> None:
    png = frame(56)
    port, session, catalog, executor = port_for(
        [(png, observation(MainScene.BATTLE, confidence=0.84))]
    )

    with pytest.raises(SafetyStop, match="opponent or battle"):
        port.deploy(FakeToken())

    assert session.taps == []
    assert session.backs == 0
    assert catalog.builtin_calls == []
    assert executor.calls == []
```

- [ ] **Step 2: Change the offline replay to reproduce the real transition**

In
`test_offline_runtime_confirms_army_before_replaying_main_village_battle`,
change the observation consumed by `port.deploy()` from
`observation(MainScene.OPPONENT)` to `observation(MainScene.BATTLE)`.

Keep the preceding accepted observation as `MainScene.OPPONENT` with readable
resources. Keep the following `MainScene.BATTLE` observation used while waiting
for the result. The expected tap sequence must remain unchanged.

- [ ] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\main_village\test_port.py::test_active_battle_loads_explicit_direction_and_executes_validated_program `
  tests\main_village\test_port.py::test_low_confidence_active_battle_causes_zero_deployment_input `
  tests\integration\test_main_village_offline.py::test_offline_runtime_confirms_army_before_replaying_main_village_battle `
  -q
```

Expected: the two trusted-transition cases fail with
`Expected confirmed opponent scene`; the low-confidence case fails only
because the diagnostic does not yet name the allowed transition.

- [ ] **Step 4: Implement the minimal trusted-scene precondition**

In `MainVillageDevicePort.deploy()`, replace the exact `OPPONENT` requirement
with a local trusted allowed-scene check:

```python
if (
    not self._is_trusted(observation)
    or observation.scene not in (MainScene.OPPONENT, MainScene.BATTLE)
):
    raise SafetyStop("Expected confirmed opponent or battle scene")
```

Do not change `_require_scene()` because all navigation actions still require
one exact scene.

- [ ] **Step 5: Run GREEN and focused regression verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\main_village\test_port.py `
  tests\integration\test_main_village_offline.py `
  -q
```

Expected: all focused tests pass. Existing `OPPONENT` deployment remains green,
the new trusted `BATTLE` path executes, and unsafe scenes issue zero input.

- [ ] **Step 6: Run full verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy --strict src
uv lock --check
uv build --wheel
git diff --check
```

Expected: every command exits `0`; the only allowed skip is the existing
Windows symlink-permission test.

- [ ] **Step 7: Commit**

Commit the implementation and tests with:

```text
fix: deploy after main battle transition
```
