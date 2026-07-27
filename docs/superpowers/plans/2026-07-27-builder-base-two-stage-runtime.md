# Builder Base Two-Stage Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a one-emulator Builder Base mode that deploys every available camp, activates a
Battle Copter or Battle Machine on bounded timing, handles the second battle area when present,
and returns home without enabling wall execution or Clan Games.

**Architecture:** Builder Base gets its own domain, vision, deployment, port, and engine modules.
It reuses `DeviceSession`, `CancellationToken`, `BotController`, `AutomationRuntime`, the event
bus, geometry types, and template matcher, but it does not inherit or duplicate
`MainVillageDevicePort`. Scene decisions come from the live 1600×900 fixtures captured on
2026-07-27; stage-one deployment points come from the red deployment boundary, while stage-two
points come from the approved `deploy_zone.onnx` segmentation model only after the damage reader
confirms the second area.

**Tech Stack:** Python 3.12, Pydantic 2, NumPy 2, OpenCV 4, ONNX Runtime 1.x, Pillow,
CustomTkinter, pytest, Ruff, strict mypy.

## Global Constraints

- Only `BotMode.BUILDER_BASE` is enabled by this plan. Main Village behavior remains unchanged and
  Clan Games remains disabled with `Chưa triển khai`.
- The engine never changes the selected top-level mode.
- Live input still requires a process-verified MuMu session and the explicit
  `Cho phép thao tác trực tiếp` checkbox. Session loss seals `DeviceSession` input authority.
- Feature code uses only typed `DeviceSession.tap`, `swipe`, `press_back`, screenshot, and
  cancellation interfaces. No generic shell or generic input method may be added.
- Reference coordinates are `1600×900` landscape and are transformed only from a fully decoded,
  current PNG framebuffer.
- Scene anchors use `SCENE_THRESHOLD = 0.90`; deployable-card arrows use
  `CARD_THRESHOLD = 0.85`; attack digits and `%` use `DAMAGE_THRESHOLD = 0.90`.
- Verified live anchors are:
  `start_attack_n.png`, `attack_button.png`, `find_match_n.png`, `battle_copter.png`,
  `battle_copter_a.png`, `battle_machine.png`, `battle_machine_a.png`, `switch_machine.png`,
  `end_battle.png`, and `return_home_n.png`.
- A Builder scene that is ambiguous, has a missing required center, or is below its confidence
  threshold produces zero input.
- Stage two is confirmed only while a battle is active and the attack-damage reader returns a
  value `>= 100` with confidence `>= 0.90`. A missing transition safely falls back to the normal
  result flow without forcing stage-two input.
- Stage-one deployment uses a red-boundary detector and requires at least three separated boundary
  sides. Stage-two deployment uses `deploy_zone.onnx` only after stage-two confirmation, with
  model confidence `>= 0.40`, valid-mask area `>= 2000` pixels, and safe-point clearance
  `>= 12` pixels.
- Deployment points must stay in reference battlefield rectangle
  `Rect(180, 100, 1420, 700)` and outside:
  `Rect(0, 540, 220, 700)` (End Battle),
  `Rect(180, 540, 520, 700)` (Boost Heroes), and
  `Rect(1420, 0, 1600, 250)` (resource/gem chrome).
- Every card selection is derived from a live `switch_machine.png` match in the bottom bar. The
  executor captures again after every deployed unit and stops when the arrow disappears. Maximum
  deployment inputs are `12` per stage and `24` per battle.
- The ability center is the matched `battle_copter_a.png` or `battle_machine_a.png` center. If both
  are present or neither is confidently present, no ability tap occurs.
- Default ability timing is: first attempt after `10` seconds, interval `15` seconds, maximum `8`
  attempts per battle. All three settings are editable, bounded, atomic, and persisted.
- Default `max_battles_per_run` is `1`; `0` means continuous until cancellation; positive `N`
  means exactly `N` confirmed returns to Builder Base.
- No automatic gem spending. No tap may intersect any exclusion rectangle.
- Wall policy remains independently persisted for Builder Base, but wall execution is not added by
  this plan and counters are not reset.
- All live captures and diagnostics are read-only. Automated input is not considered live-validated
  until the operator completes the documented one-battle gate.

---

### Task 1: Builder Fixtures, Domain Models, Assets, and Vision

**Files:**
- Create: `tests/fixtures/builder_base/home_1600x900.png`
- Create: `tests/fixtures/builder_base/attack_menu_1600x900.png`
- Create: `tests/fixtures/builder_base/stage1_prep_1600x900.png`
- Create: `tests/fixtures/builder_base/stage2_battle_1600x900.png`
- Create: `tests/fixtures/builder_base/result_1600x900.png`
- Create: `src/autococ/builder_base/__init__.py`
- Create: `src/autococ/builder_base/models.py`
- Create: `src/autococ/builder_base/assets.py`
- Create: `src/autococ/builder_base/vision.py`
- Test: `tests/builder_base/test_models.py`
- Test: `tests/builder_base/test_assets.py`
- Test: `tests/builder_base/test_vision.py`

**Interfaces:**
- Consumes: `TemplateMatcher.find_best`, `Point`, `Rect`, and the project-owned template tree.
- Produces: `BuilderScene`, `BuilderObservation`, `BuilderBaseAssetRegistry`,
  `BuilderDamageReader.read`, and `BuilderBaseVision.observe`.

- [ ] **Step 1: Copy the five approved live fixtures and write failing scene tests**

Copy, without recompression:

```powershell
New-Item -ItemType Directory -Force tests\fixtures\builder_base
Copy-Item D:\COC\AutoCOCPython\diagnostics\builder-base-home-live.png tests\fixtures\builder_base\home_1600x900.png
Copy-Item D:\COC\AutoCOCPython\diagnostics\builder-base-attack-menu-live.png tests\fixtures\builder_base\attack_menu_1600x900.png
Copy-Item D:\COC\AutoCOCPython\diagnostics\builder-base-opponent-stage1-live.png tests\fixtures\builder_base\stage1_prep_1600x900.png
Copy-Item D:\COC\AutoCOCPython\diagnostics\builder-base-stage2-live.png tests\fixtures\builder_base\stage2_battle_1600x900.png
Copy-Item D:\COC\AutoCOCPython\diagnostics\builder-base-result-live.png tests\fixtures\builder_base\result_1600x900.png
```

Create fixture-driven tests with these exact expectations:

```python
@pytest.mark.parametrize(
    ("fixture_name", "expected_scene"),
    [
        ("home_1600x900.png", BuilderScene.HOME),
        ("attack_menu_1600x900.png", BuilderScene.MATCH_MENU),
        ("stage1_prep_1600x900.png", BuilderScene.STAGE1_PREP),
        ("stage2_battle_1600x900.png", BuilderScene.STAGE2_BATTLE),
        ("result_1600x900.png", BuilderScene.RESULT),
    ],
)
def test_live_fixture_scene_mapping(
    assets: BuilderBaseAssetRegistry,
    fixture_name: str,
    expected_scene: BuilderScene,
) -> None:
    frame = cv2.imread(str(FIXTURES / fixture_name), cv2.IMREAD_COLOR)
    assert BuilderBaseVision(assets).observe(frame).scene is expected_scene
```

- [ ] **Step 2: Run the scene tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\builder_base\test_models.py tests\builder_base\test_assets.py tests\builder_base\test_vision.py -q
```

Expected: collection fails because `autococ.builder_base` does not exist.

- [ ] **Step 3: Implement immutable Builder domain and strict asset loading**

Implement these public shapes:

```python
class BuilderScene(StrEnum):
    HOME = "home"
    MATCH_MENU = "match_menu"
    STAGE1_PREP = "stage1_prep"
    BATTLE = "battle"
    STAGE2_BATTLE = "stage2_battle"
    RESULT = "result"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Viewport:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class BuilderObservation:
    scene: BuilderScene
    confidence: float
    viewport: Viewport
    attack_center: Point | None = None
    find_center: Point | None = None
    end_center: Point | None = None
    return_center: Point | None = None
    ability_center: Point | None = None
    deployable_cards: tuple[Point, ...] = ()
    damage_percent: int | None = None
    damage_confidence: float = 0.0

    def all_centers(self) -> tuple[Point, ...]:
        optional = (
            self.attack_center,
            self.find_center,
            self.end_center,
            self.return_center,
            self.ability_center,
        )
        return tuple(center for center in optional if center is not None) + self.deployable_cards
```

`BuilderBaseAssetRegistry` must resolve from an explicit project asset root, load with
`cv2.IMREAD_COLOR`, reject missing/empty/non-file paths, and return immutable cached arrays backed
by immutable bytes. It exposes named scene templates, `digits/attack/0.png` through `9.png`,
`digits/attack/pt.png`, card arrows, both machines, and both active-machine templates.

- [ ] **Step 4: Implement damage OCR and deterministic scene precedence**

`BuilderDamageReader` examines reference ROI `Rect(1320, 600, 1600, 720)`, anchors `%`, collects
ordered digit matches immediately to its left with non-maximum suppression, and returns only
`0..200`:

```python
def read(self, frame: NDArray[np.uint8]) -> tuple[int, float] | None:
    percent = self._matcher.find_best(roi, self._percent, threshold=0.90)
    if percent is None:
        return None
    digits = self._ordered_digits_left_of_percent(roi, percent)
    if not digits:
        return None
    value = int("".join(str(digit.value) for digit in digits))
    confidence = min(percent.score, *(digit.score for digit in digits))
    return (value, confidence) if 0 <= value <= 200 else None
```

Scene precedence is `RESULT`, `MATCH_MENU`, `HOME`, `STAGE1_PREP`, `STAGE2_BATTLE`, `BATTLE`,
`UNKNOWN`. `STAGE1_PREP` requires a non-active machine plus at least one bottom-bar card arrow.
`BATTLE` requires `end_battle.png`; `STAGE2_BATTLE` additionally requires damage `>= 100`.
Multiple active-machine matches within `0.05` confidence are ambiguous and yield no ability center.

- [ ] **Step 5: Add negative and live-value coverage**

Tests must prove:

```python
def test_live_stage_two_reads_112_percent(vision: BuilderBaseVision) -> None:
    observation = vision.observe(read_fixture("stage2_battle_1600x900.png"))
    assert observation.damage_percent == 112
    assert observation.damage_confidence >= 0.90


def test_constant_blank_and_low_confidence_frames_fail_closed(
    vision: BuilderBaseVision,
) -> None:
    observation = vision.observe(np.zeros((900, 1600, 3), dtype=np.uint8))
    assert observation.scene is BuilderScene.UNKNOWN
    assert observation.all_centers() == ()
```

Also verify exact live matched centers fall within their visible controls and arrays/caches cannot
be mutated.

- [ ] **Step 6: Run focused tests and commit**

Run the focused tests, Ruff on the new package/tests, strict mypy, and `git diff --check`.

Commit:

```powershell
git add src\autococ\builder_base tests\builder_base tests\fixtures\builder_base
git commit -m "feat: recognize builder base battle scenes"
```

---

### Task 2: Safe Builder Card Deployment and Stage-Specific Zones

**Files:**
- Create: `src/autococ/builder_base/deployment.py`
- Test: `tests/builder_base/test_deployment.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Consumes: `DeviceSession`, `BuilderBaseAssetRegistry`, `TemplateMatcher`, `ScreenGeometry`,
  `CancellationToken`.
- Produces: `BuilderDeployZoneDetector.points_for_stage`,
  `BuilderCardScanner.deployable_cards`, and
  `BuilderDeploymentExecutor.deploy_remaining`.

- [ ] **Step 1: Write failing live-zone and fake-session tests**

Test exact safety behavior:

```python
def test_stage_one_points_are_outside_live_red_boundary_and_ui_exclusions() -> None:
    points = detector.points_for_stage(read_fixture("stage1_prep_1600x900.png"), stage=1)
    assert len(points) >= 2
    assert all(point_in_rect(BATTLEFIELD, point) for point in points)
    assert all(
        not point_in_rect(exclusion, point)
        for exclusion in BUILDER_EXCLUSIONS
        for point in points
    )


def test_stage_two_onnx_point_is_in_verified_live_mask() -> None:
    points = detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)
    assert points
    assert all(point_in_rect(BATTLEFIELD, point) for point in points)


def test_each_unit_recaptures_until_card_arrow_disappears() -> None:
    executor.deploy_remaining(first_frame, stage=1, token=token, allow_empty=False)
    assert session.actions == [
        ("tap", expected_card_center.x, expected_card_center.y),
        ("tap", expected_zone_point.x, expected_zone_point.y),
        # repeated only while the fresh frame still exposes that card arrow
    ]
    assert session.capture_count == deployed_units
```

- [ ] **Step 2: Run deployment tests and verify RED**

Expected: import failure for `autococ.builder_base.deployment`.

- [ ] **Step 3: Add ONNX Runtime and implement the two zone detectors**

Add:

```toml
"onnxruntime>=1.20,<2",
```

Then run `uv lock`.

Stage one thresholds the two HSV red ranges, rejects fewer than `300` red pixels or fewer than
three separated sides, and derives outward points with a `30` pixel margin. Stage two letterboxes
RGB input to `1280×1280`, runs `deploy_zone.onnx`, decodes YOLOv8-seg outputs
`[1, 37, 33600]` and `[1, 32, 320, 320]`, applies confidence `0.40` and NMS IoU `0.50`, unions
masks, removes letterbox padding, subtracts exclusions, and chooses farthest distance-transform
points with clearance `>= 12`.

Any tensor shape change, non-finite output, empty valid mask, insufficient area, or unsafe point
raises `BuilderDeploymentSafetyError` before input.

- [ ] **Step 4: Implement fresh-frame card deployment**

`BuilderCardScanner` searches only `Rect(80, 720, 1300, 900)` for all
`switch_machine.png` matches `>= 0.85`, deduplicates within `24` pixels, and maps an arrow to its
card selection center by reference offset `(-20, -45)`.

The module owns these strict helpers instead of extending shared geometry or trusting malformed
captures:

```python
def point_in_rect(rect: Rect, point: Point) -> bool:
    return rect.left <= point.x < rect.right and rect.top <= point.y < rect.bottom


def decode_verified_png(payload: bytes) -> NDArray[np.uint8]:
    encoded = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise BuilderDeploymentSafetyError("Unable to decode current Builder Base frame")
    return frame
```

`deploy_remaining`:

```python
def deploy_remaining(
    self,
    frame: NDArray[np.uint8],
    *,
    stage: Literal[1, 2],
    token: CancellationToken,
    allow_empty: bool,
) -> int:
    deployed = 0
    current = frame
    points = self._zones.points_for_stage(current, stage=stage)
    while deployed < MAX_STAGE_DEPLOYMENTS:
        token.checkpoint()
        cards = self._cards.deployable_cards(current)
        if not cards:
            if deployed == 0 and not allow_empty:
                raise BuilderDeploymentSafetyError("No deployable Builder Base card")
            return deployed
        card = cards[0]
        point = points[deployed % len(points)]
        self._validate_safe(card, point, current)
        self._session.tap(token, card.x, card.y)
        self._session.tap(token, point.x, point.y)
        deployed += 1
        current = decode_verified_png(self._session.capture_png())
    raise BuilderDeploymentSafetyError("Builder deployment input ceiling reached")
```

Both tap coordinates are validated against framebuffer bounds and exclusions immediately before
each typed input. Total stage limits remain `12`.

- [ ] **Step 5: Cover failure and cancellation boundaries**

Tests cover malformed ONNX outputs, confidence `0.399`, clearance `11`, mask UI overlap, ambiguous
arrows, unsafe transformed points, cancellation before card tap, cancellation between card/map
taps, session revocation, stage-one empty cards failing, and stage-two empty cards succeeding with
zero input.

- [ ] **Step 6: Run focused tests and commit**

Run deployment tests, dependency lock check, Ruff, strict mypy, and diff check.

Commit:

```powershell
git add pyproject.toml uv.lock src\autococ\builder_base\deployment.py tests\builder_base\test_deployment.py
git commit -m "feat: deploy builder base camps safely"
```

---

### Task 3: Builder Device Port and Two-Stage Engine

**Files:**
- Create: `src/autococ/builder_base/port.py`
- Create: `src/autococ/builder_base/engine.py`
- Test: `tests/builder_base/test_port.py`
- Test: `tests/builder_base/test_engine.py`

**Interfaces:**
- Consumes: Task 1 observations, Task 2 executor, `DeviceSession`, `EventBus`,
  `BuilderBaseSettings`, `CancellationToken`.
- Produces: `BuilderBasePort`, `BuilderBaseDevicePort`, and `BuilderBaseEngine.run`.

- [ ] **Step 1: Write failing port tests for matched-center-only actions**

Tests must assert exact ordering:

```python
def test_port_uses_only_confirmed_centers() -> None:
    port.open_attack(home_observation, token)
    port.find_match(match_observation, token)
    port.use_ability(battle_observation, token)
    port.return_home(result_observation, token)
    assert session.actions == [
        ("tap", home_observation.attack_center.x, home_observation.attack_center.y),
        ("tap", match_observation.find_center.x, match_observation.find_center.y),
        ("tap", battle_observation.ability_center.x, battle_observation.ability_center.y),
        ("tap", result_observation.return_center.x, result_observation.return_center.y),
    ]
```

Low confidence, wrong scene, missing center, ambiguous machine, unsafe region, cancellation, or
revoked session must leave actions empty.

- [ ] **Step 2: Write failing engine tests for both stage paths**

Two-stage fake-port order:

```python
assert port.calls == [
    "observe:home",
    "open_attack",
    "wait:match_menu",
    "find_match",
    "wait:stage1_prep",
    "deploy:stage1",
    "monitor:stage1",
    "deploy:stage2",
    "monitor:stage2",
    "wait:result",
    "return_home",
    "wait:home",
]
```

One-stage fallback omits `deploy:stage2` and `monitor:stage2`. Completion increments only after
confirmed Builder Home.

- [ ] **Step 3: Run focused tests and verify RED**

Expected: missing port/engine modules.

- [ ] **Step 4: Implement bounded port polling and ability scheduling**

Use exact defaults:

```python
POLL_INTERVAL_S = 2.0
HOME_TIMEOUT_S = 30.0
MATCH_MENU_TIMEOUT_S = 30.0
OPPONENT_TIMEOUT_S = 60.0
BATTLE_TIMEOUT_S = 240.0
RESULT_TIMEOUT_S = 30.0
```

Every poll captures a fresh PNG, checks cancellation, and returns only confirmed observations.
Ability attempts begin after the persisted first delay, repeat at the persisted interval, and stop
at `ability_max_uses`. A missing ability center records a skipped attempt and sends no input.

- [ ] **Step 5: Implement the engine state machine**

The monitor returns:

```python
class BattleOutcome(StrEnum):
    SECOND_STAGE = "second_stage"
    RESULT = "result"
```

Stage one returns `SECOND_STAGE` only for active battle plus confirmed damage `>= 100`. If
`two_stage_enabled` is false, the engine monitors directly to result. Stage two deploys from a
fresh frame with `allow_empty=True`, then monitors to result. All timeouts raise `SafetyStop` and
publish a diagnostic event without Back or blind recovery.

- [ ] **Step 6: Add cancellation and run-limit regression coverage**

Cover cancellation before/after every port call, during ability waits, during each stage deployment,
and before Return Home. Add an `N=3` real-engine fake-port test and a test-only bound for continuous
mode. No action may occur after the next checkpoint following cancellation.

- [ ] **Step 7: Run focused tests and commit**

Commit:

```powershell
git add src\autococ\builder_base\port.py src\autococ\builder_base\engine.py tests\builder_base\test_port.py tests\builder_base\test_engine.py
git commit -m "feat: orchestrate two-stage builder battles"
```

---

### Task 4: Persisted Settings, Runtime Composition, and Builder UI

**Files:**
- Modify: `src/autococ/config/models.py`
- Modify: `src/autococ/runtime.py`
- Modify: `src/autococ/__main__.py`
- Modify: `src/autococ/ui/view_model.py`
- Modify: `src/autococ/ui/app.py`
- Modify: `tests/config/test_store.py`
- Modify: `tests/test_runtime.py`
- Modify: `tests/ui/test_view_model.py`
- Modify: `tests/ui/test_runtime_controls.py`

**Interfaces:**
- Consumes: `BuilderBaseEngine`, current controller/session authority, atomic `ConfigStore`.
- Produces: `BuilderBaseFactory`, Builder runtime dispatch, and an enabled Builder page.

- [ ] **Step 1: Write failing defaults and atomic-persistence tests**

Require:

```python
assert settings.two_stage_enabled is True
assert settings.combo_name == "spread_all"
assert settings.ability_first_delay_s == 10.0
assert settings.ability_interval_s == 15.0
assert settings.ability_max_uses == 8
assert settings.max_battles_per_run == 1
```

Bounds are first delay `1..60`, interval `5..60`, max uses `1..12`, run limit `>= 0`. Invalid UI
updates leave in-memory config and stored JSON unchanged.

- [ ] **Step 2: Write failing runtime and top-level isolation tests**

Builder selection must construct exactly one Builder engine from a deep snapshot; Main remains
unchanged; Clan Games still raises `UnsupportedModeError`. Test `1`, `3`, and `0` run-limit
mapping through completed battles, not only constructor arguments.

- [ ] **Step 3: Run focused tests and verify RED**

Expected: Builder runtime remains unsupported and Builder UI Start remains disabled.

- [ ] **Step 4: Add Builder factory and runtime dispatch**

Extend runtime types:

```python
BuilderBaseFactory = Callable[[DeviceSession, BuilderBaseSettings, EventBus], RunnableEngine]
```

`AutomationRuntime.worker()` dispatches by the explicit snapshot mode. `build_builder_base_factory`
uses only `application_base_dir()/assets`, the exact connected session, Builder exclusions, and the
persisted settings. It never accepts a path from CWD or from the old reference installation.

- [ ] **Step 5: Render and persist the Builder page**

The Builder page exposes:

- `Đánh đủ hai khu vực` checkbox.
- `Kỹ năng lần đầu (giây)` default `10`.
- `Lặp kỹ năng mỗi (giây)` default `15`.
- `Số lần kỹ năng tối đa` default `8`.
- `Số trận mỗi lần chạy (0 = liên tục)` default `1`.
- Existing independent wall controls, visibly labeled as stored policy only until wall execution.

`_can_start` accepts Main or Builder, but never Clan Games. It still requires a verified current
session, explicit live-input arm, controller idle state, and no stop/start transition.

- [ ] **Step 6: Run focused tests and commit**

Commit:

```powershell
git add src\autococ\config\models.py src\autococ\runtime.py src\autococ\__main__.py src\autococ\ui tests\config\test_store.py tests\test_runtime.py tests\ui
git commit -m "feat: enable builder base runtime controls"
```

---

### Task 5: Offline End-to-End Replay, Documentation, and Live Gate

**Files:**
- Create: `tests/integration/test_builder_base_offline.py`
- Create: `docs/builder-base-operator-checklist.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: complete Builder runtime and the five approved fixtures.
- Produces: deterministic offline safety evidence and the operator workflow.

- [ ] **Step 1: Write a failing two-stage integration replay**

The replay must feed:

```text
HOME -> MATCH_MENU -> STAGE1_PREP -> BATTLE(75%) ->
STAGE2_BATTLE(112%) -> RESULT -> HOME
```

It asserts exact input ordering, a fresh capture between every deployed unit, matched-center ability
taps only, no exclusion intersection, stage-two deployment from the ONNX-derived live mask, and one
confirmed battle completion.

- [ ] **Step 2: Add one-stage fallback and revocation integration cases**

The fallback feeds:

```text
HOME -> MATCH_MENU -> STAGE1_PREP -> BATTLE(75%) -> RESULT -> HOME
```

and asserts zero stage-two deployment. A revocation injected after any stage checkpoint must produce
no later input vector.

- [ ] **Step 3: Run integration tests and verify RED, then implement only missing seams**

No production test-only method may be added. Use dependency injection already defined by the port,
asset, and runtime interfaces.

- [ ] **Step 4: Document the one-battle operator gate**

The checklist must require:

1. Open MuMu and manually enter Builder Base Home.
2. Run read-only `--diagnose` and inspect Home recognition.
3. Keep `Số trận mỗi lần chạy = 1`.
4. Arm live input explicitly.
5. Watch Home → Find Now → stage one deployment → ability → optional stage two → result → Home.
6. Stop immediately on any incorrect center and keep diagnostics.
7. Set `0` only after the one-battle gate succeeds.

State clearly that Builder wall execution and Clan Games are still not implemented.

- [ ] **Step 5: Run complete verification and commit**

Run:

```powershell
uv lock --check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
git diff --check
```

Commit:

```powershell
git add tests\integration\test_builder_base_offline.py docs\builder-base-operator-checklist.md README.md
git commit -m "test: verify builder base runtime offline"
```

Run one final read-only diagnose if MuMu remains process-verified. Do not send live input from tests
or diagnostics.

---

## Plan Self-Review

- Spec coverage: Builder Base two-stage flow, one-stage fallback, remaining-troop rescan, bounded
  Battle Machine/Copter abilities, result/Home confirmation, mode isolation, cancellation, and
  no-gem behavior are assigned to Tasks 1–5.
- Scope: wall execution and Clan Games are explicit later milestones; no Smart mode or automatic
  village switching is introduced.
- Type consistency: `BuilderObservation`, `BuilderBaseFactory`,
  `BuilderDeploymentExecutor.deploy_remaining`, `BuilderBasePort`, and `BuilderBaseEngine` are
  defined before their consumers.
- Evidence: every clickable scene/template and every live confidence threshold is tied to the five
  captured 1600×900 fixtures. `deploy_zone.onnx` is never used to infer stage identity.
- Placeholder scan: no unresolved marker or unspecified implementation step remains.
