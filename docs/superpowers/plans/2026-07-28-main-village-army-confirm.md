# Main Village My Army Confirmation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Support the current two-step Main Village flow `Find a Match → My Army → Attack → Opponent` without breaking the legacy direct-to-opponent flow.

**Architecture:** Add a fail-closed `ARMY_REVIEW` scene recognized only when two independent templates match in bounded regions: the `My Army` title and the green `Attack!` button. Extend the port with typed multi-scene waiting and a scene-confirmed confirmation tap; let the engine accept either the new intermediate scene or a legacy direct opponent, with no blind coordinates or recovery input.

**Tech Stack:** Python 3.12, OpenCV, Pydantic, pytest, Ruff, mypy.

## Global Constraints

- Do not send ADB input or interact with live MuMu during implementation, tests, or review.
- The approved native capture is `D:\COC\AutoCOCPython\diagnostics\main-village-my-army-native-20260728-16384.png`, exactly `1600×900`.
- Copy that capture unchanged to `tests/fixtures/main_village/army_review_1600x900.png` and assert its SHA-256 explicitly.
- Create `assets/templates/main_army_title.png` from the exact crop box `(245, 68, 405, 115)`.
- Create `assets/templates/main_army_attack.png` from the exact crop box `(1258, 766, 1569, 838)`.
- `ARMY_REVIEW` is trusted only when both title and attack templates match at the existing scene threshold; one anchor alone must remain `UNKNOWN`.
- All taps must use a matched action center from the same trusted observation. No fixed-coordinate fallback, generic Back recovery, retries, or gem interaction.
- Preserve Builder Base, walls, Clan Games, ADB session authorization, deployment behavior, resource thresholds, and disabled-army wait behavior.
- Preserve the legacy direct `Find a Match → Opponent` path without an extra opponent capture.

---

### Task 1: Add approved My Army assets and fail-closed scene recognition

**Files:**
- Copy: `tests/fixtures/main_village/army_review_1600x900.png`
- Create: `assets/templates/main_army_title.png`
- Create: `assets/templates/main_army_attack.png`
- Modify: `src/autococ/main_village/models.py`
- Modify: `src/autococ/main_village/assets.py`
- Modify: `src/autococ/main_village/vision.py`
- Test: `tests/main_village/test_assets.py`
- Test: `tests/main_village/test_vision.py`
- Include: `docs/superpowers/plans/2026-07-28-main-village-army-confirm.md`

**Interfaces:**
- Produces: `MainScene.ARMY_REVIEW`.
- Produces action role: `"army_attack"` in `MainObservation.action_centers`.
- Produces template roles: `"army_title"` and `"army_attack"`.

- [x] **Step 1: Write failing asset and fixture tests**

Add the two required filenames to the exact `REQUIRED_TEMPLATES` assertion. Add the approved fixture hash to `FIXTURE_HASHES`.

Add a test that instantiates the real registry and asserts both templates are decoded, immutable images.

- [x] **Step 2: Write failing vision tests**

Add a real-fixture test:

```python
def test_observes_current_my_army_review_fixture(vision: MainVillageVision) -> None:
    observation = vision.observe(
        (FIXTURE_ROOT / "army_review_1600x900.png").read_bytes()
    )

    assert observation.scene is MainScene.ARMY_REVIEW
    assert observation.scene_confidence >= 0.85
    assert observation.action_centers["army_attack"].x >= round(1600 * 0.65)
    assert observation.action_centers["army_attack"].y >= round(900 * 0.65)
    assert observation.resources == OpponentResources.unreadable()
```

Add two fail-closed cases by blanking each exact anchor region in separate copies of the fixture. Each must return `UNKNOWN` with no action centers.

- [x] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_assets.py tests\main_village\test_vision.py -q
```

Expected: failures for missing asset roles, missing fixture/templates, and missing `ARMY_REVIEW`.

- [x] **Step 4: Create approved binary assets**

Copy the approved native capture unchanged to the fixture path. Crop the two exact boxes from the same source into the exact template paths. Do not rescale, recolor, enhance, or synthesize pixels.

- [x] **Step 5: Implement minimal scene model and registry changes**

Add:

```python
class MainScene(StrEnum):
    ...
    ARMY_REVIEW = "army_review"
```

Register:

```python
"army_title": "main_army_title.png",
"army_attack": "main_army_attack.png",
```

- [x] **Step 6: Implement two-anchor bounded recognition**

After result/opponent/battle checks and before Match Menu/Home checks:

- Search `army_title` only in the upper-left region `frame[:round(height * 0.25), :round(width * 0.45)]`.
- Search `army_attack` only in the lower-right region `frame[round(height * 0.65):, round(width * 0.60):]`.
- Return `ARMY_REVIEW` only when both match.
- Confidence is `min(title.score, attack.score)`.
- Offset only the attack center back to full-frame coordinates and expose it as `"army_attack"`.

- [x] **Step 7: Run GREEN and task verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_assets.py tests\main_village\test_vision.py -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy --strict src
git diff --check
```

- [x] **Step 8: Commit**

Commit message:

`feat: recognize main village army review`

---

### Task 2: Confirm My Army and preserve legacy matchmaking

**Files:**
- Modify: `src/autococ/main_village/engine.py`
- Modify: `src/autococ/main_village/port.py`
- Test: `tests/main_village/test_engine.py`
- Test: `tests/main_village/test_port.py`
- Test: `tests/integration/test_main_village_offline.py`

**Interfaces:**
- Consumes: `MainScene.ARMY_REVIEW` and action center `"army_attack"` from Task 1.
- Produces: `MainVillageDevicePort.wait_for_any_scene(...) -> MainObservation`.
- Produces: `MainVillageDevicePort.confirm_army_attack(token) -> None`.

- [ ] **Step 1: Write failing port tests**

Add tests proving:

- Trusted `ARMY_REVIEW` with `"army_attack"` taps exactly that center once.
- Missing, low-confidence, or out-of-viewport center raises `SafetyStop` with zero input.
- `wait_for_any_scene()` returns either trusted `ARMY_REVIEW` or `OPPONENT`.
- Unexpected/unknown frames time out with bounded cancellation-aware waits and no input.

- [ ] **Step 2: Write failing engine tests**

Add a two-step flow:

```text
HOME → MATCH_MENU → ARMY_REVIEW → OPPONENT → RESULT → HOME
```

Assert:

```text
wait HOME → open_attack → wait MATCH_MENU → find_match
→ wait_any {ARMY_REVIEW, OPPONENT} → confirm_army_attack
→ wait OPPONENT → deploy → wait RESULT → return_home → wait HOME
```

Assert phases contain `army_review_confirmed` immediately before the confirmation action and then `matchmaking`.

Update the legacy direct-opponent test to prove its first `OPPONENT` observation is passed into opponent search without a second capture.

- [ ] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_engine.py tests\main_village\test_port.py tests\integration\test_main_village_offline.py -q
```

Expected: failures because the new port methods and engine branch do not exist.

- [ ] **Step 4: Implement typed multi-scene waiting**

Add:

```python
def wait_for_any_scene(
    self,
    token: CancellationToken,
    expected: frozenset[MainScene],
    *,
    timeout_s: float,
    interval_s: float = POLL_INTERVAL_S,
) -> MainObservation:
```

Require a non-empty set that excludes `UNKNOWN`. Poll with the same trust gate, timeout accounting, and cancellation semantics as `wait_for_scene`. Make existing `wait_for_scene` delegate to this method with a one-item set.

- [ ] **Step 5: Implement scene-confirmed Army tap**

Add:

```python
def confirm_army_attack(self, token: CancellationToken) -> None:
    self._tap_for_scene(token, MainScene.ARMY_REVIEW, "army_attack")
```

- [ ] **Step 6: Implement dual matchmaking entry**

After successful `find_match`, publish `matchmaking` and wait for either `ARMY_REVIEW` or `OPPONENT`.

- If `ARMY_REVIEW`, require the trusted scene, publish `army_review_confirmed`, tap once, publish `matchmaking` again, and then wait normally for the first opponent.
- If `OPPONENT`, pass that already-confirmed observation to opponent search.

Change `_run_opponent_search()` to accept `initial: MainObservation | None = None`; consume it only once and retain all current resource, skip, timeout, and skip-limit behavior.

- [ ] **Step 7: Add offline integration replay**

Replay the new two-step path and assert the only added input before opponent processing is the exact matched `"army_attack"` center. Keep the existing replay as the legacy path guard.

- [ ] **Step 8: Run focused and full verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village tests\integration\test_main_village_offline.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy --strict src
uv lock --check
git diff --check
```

Expected: all commands exit `0`; the only allowed skip is the existing Windows symlink-permission test.

- [ ] **Step 9: Commit**

Commit message:

`feat: confirm army before main matchmaking`
