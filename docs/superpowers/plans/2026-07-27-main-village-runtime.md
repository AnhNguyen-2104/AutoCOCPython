# Main Village Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the read-only MuMu foundation into a fail-closed Main Village farming runtime that can navigate matchmaking, filter opponents, execute validated deployment combos, return home, and expose working Start/Pause/Stop controls.

**Architecture:** Typed input stays behind `DeviceSession`; feature code consumes a screenshot-driven `MainVillagePort` and never constructs raw ADB commands. Vision, resource reading, combo validation, deployment, orchestration, and GUI lifecycle remain separate so Builder Base, walls, and Clan Games can reuse the runtime without changing `BotController`.

**Tech Stack:** Python 3.12, Pydantic 2, OpenCV, NumPy, Pillow, CustomTkinter, pytest, Ruff, strict mypy, MuMuPlayer ADB.

## Global Constraints

- Control exactly one verified MuMuPlayer endpoint in this milestone.
- Do not import, execute, decompile, or depend on the reference `.pyd` modules, executables, license system, anti-tampering code, or updater.
- Do not expose public generic `shell`, `exec_out`, or arbitrary command methods.
- Every input action must be a typed `DeviceSession` method and must call a cancellation checkpoint immediately before ADB execution.
- Use the decoded screenshot dimensions for input bounds and coordinate transforms; do not use portrait `wm size` as the landscape framebuffer size.
- No input action may occur from an unknown scene, a confidence below the configured threshold, an invalid combo, an out-of-bounds coordinate, or a missing troop/spell/hero icon.
- Never click a gem button or infer a fallback click location.
- The removed Smart mode remains excluded.
- Configuration is snapshotted when Start is pressed; worker threads never mutate the dashboard configuration.
- GUI widgets are updated only on the Tk thread through queued events.
- Main Village is the only enabled automation mode in this plan. Builder Base, wall execution, and Clan Games are subsequent plans.
- Live input requires a connected process-verified MuMu endpoint and an explicit `Cho phép thao tác trực tiếp` checkbox.
- Use test-first RED/GREEN cycles for every production behavior and keep existing tests green.

---

### Task 1: Typed ADB Input and Landscape Frame Geometry

**Files:**
- Modify: `src/autococ/adb/runner.py`
- Modify: `src/autococ/adb/session.py`
- Modify: `src/autococ/controller.py`
- Modify: `src/autococ/adb/__init__.py`
- Modify: `tests/adb/test_runner.py`
- Modify: `tests/adb/test_session.py`
- Modify: `tests/test_controller.py`

**Interfaces:**
- Consumes: private `AdbRunner._run`, `CancellationToken.checkpoint`, existing PNG capture.
- Produces:
  - `AdbRunner.tap(serial: str, x: int, y: int) -> None`
  - `AdbRunner.swipe(serial: str, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int) -> None`
  - `AdbRunner.press_back(serial: str) -> None`
  - `AdbRunner.launch_clash_of_clans(serial: str) -> None`
  - `DeviceSession.frame_size() -> ScreenSize`
  - typed, cancellation-aware session input methods
  - `CancellationToken.wait(seconds: float) -> None`

- [ ] **Step 1: Write failing exact-vector tests**

```python
def test_typed_input_vectors_use_only_fixed_adb_commands(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    runner = AdbRunner(tmp_path / "adb.exe", execute=recording_executor(calls))

    runner.tap("127.0.0.1:16384", 12, 34)
    runner.swipe("127.0.0.1:16384", 1, 2, 3, 4, 250)
    runner.press_back("127.0.0.1:16384")
    runner.launch_clash_of_clans("127.0.0.1:16384")

    assert calls == [
        [str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "input", "tap", "12", "34"],
        [
            str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "input", "swipe",
            "1", "2", "3", "4", "250",
        ],
        [str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "input", "keyevent", "4"],
        [
            str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "monkey",
            "-p", "com.supercell.clashofclans", "-c",
            "android.intent.category.LAUNCHER", "1",
        ],
    ]
    assert not hasattr(runner, "shell")
    assert not hasattr(runner, "exec_out")
```

- [ ] **Step 2: Run the runner tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py -v
```

Expected: FAIL because the typed methods do not exist.

- [ ] **Step 3: Implement the four fixed runner methods**

Each method delegates only to `_run` with the literal vectors asserted above and returns `None`.

- [ ] **Step 4: Write failing session-safety tests**

Test that:

- a decoded `1600x900` PNG produces `ScreenSize(1600, 900)` even if `wm size` reports `900x1600`;
- a pre-cancelled token causes zero runner input calls;
- x/y outside `[0, width)` and `[0, height)` cause zero runner calls;
- swipe duration outside `50..2000` ms causes zero runner calls;
- checkpoint occurs immediately before each valid runner call;
- `CancellationToken.wait(0.3)` is interruptible and does not use one uninterruptible sleep.

- [ ] **Step 5: Run the session/controller tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_session.py tests\test_controller.py -v
```

Expected: FAIL on the missing frame and input interfaces.

- [ ] **Step 6: Implement the minimal session safety layer**

Use Pillow only to decode PNG dimensions. Cache the latest successful frame size, validate every point, validate swipe duration, call `token.checkpoint()`, then invoke the typed runner method. Implement `wait()` as a monotonic-deadline loop with checkpoints at most every `0.1` seconds.

- [ ] **Step 7: Verify Task 1 and commit**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py tests\adb\test_session.py tests\test_controller.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git add src/autococ/adb src/autococ/controller.py tests/adb tests/test_controller.py
git commit -m "feat: add cancellation-safe typed adb input"
```

Expected: all commands exit `0`.

---

### Task 2: Main Village Scene Detection and Resource Reading

**Files:**
- Create: `src/autococ/main_village/__init__.py`
- Create: `src/autococ/main_village/models.py`
- Create: `src/autococ/main_village/assets.py`
- Create: `src/autococ/main_village/vision.py`
- Create: `tests/main_village/test_assets.py`
- Create: `tests/main_village/test_vision.py`
- Create fixture: `tests/fixtures/main_village/home_1600x900.png`
- Create fixture: `tests/fixtures/main_village/opponent_1600x900.png`

**Interfaces:**
- Consumes: `TemplateMatcher`, project-owned `assets/templates`, PNG frames.
- Produces:
  - `MainScene` enum: `HOME`, `MATCH_MENU`, `OPPONENT`, `BATTLE`, `RESULT`, `UNKNOWN`
  - immutable `SceneObservation`, `OpponentResources`, and `Viewport`
  - `MainVillageAssetRegistry.validate()`
  - `MainVillageVision.observe(png: bytes) -> MainObservation`
  - `ResourceDigitReader.read(frame: NDArray[np.uint8]) -> OpponentResources`

- [ ] **Step 1: Copy the two read-only diagnostic frames as fixtures**

Use:

```powershell
New-Item -ItemType Directory -Force `
  -Path tests\fixtures\main_village | Out-Null
Copy-Item -LiteralPath diagnostics\planning-current-2.png `
  -Destination tests\fixtures\main_village\home_1600x900.png
Copy-Item -LiteralPath diagnostics\planning-current.png `
  -Destination tests\fixtures\main_village\opponent_1600x900.png
```

Record their SHA-256 values in the tests so fixture replacement is explicit.

- [ ] **Step 2: Write failing asset-registry tests**

The registry must require these exact project-owned roles:

```python
REQUIRED_TEMPLATES = {
    "home_attack": "attack_button.png",
    "match_find": "find_match.png",
    "match_find_disabled": "find_match_n.png",
    "opponent_next": "next_button.png",
    "battle_end": "end_battle.png",
    "result_return": "return_home.png",
}
```

Test missing files, unreadable images, and a path escaping `assets/templates`; all must fail before observation.

- [ ] **Step 3: Run the asset tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_assets.py -v
```

Expected: FAIL because the registry is absent.

- [ ] **Step 4: Implement the asset registry**

Resolve every path below the canonical template root, reject symlinks/escapes, decode each image once, and expose read-only role lookup.

- [ ] **Step 5: Write failing scene and OCR tests**

Required assertions:

```python
assert vision.observe(home_png).scene is MainScene.HOME
opponent = vision.observe(opponent_png)
assert opponent.scene is MainScene.OPPONENT
assert opponent.resources.gold == 482_537
assert opponent.resources.elixir == 491_794
assert opponent.resources.dark_elixir == 3_204
assert opponent.resources.confidence >= 0.85
```

Also test:

- random/single-color frames are `UNKNOWN`;
- missing `Next` prevents `OPPONENT`;
- `Return Home` takes precedence over star-only templates;
- resource confidence below `0.85` returns no numeric result;
- viewport width/height come from the decoded frame.

- [ ] **Step 6: Run vision tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_vision.py -v
```

Expected: FAIL because detectors/readers are absent.

- [ ] **Step 7: Implement fixture-backed detection**

Use template matching inside normalized ROIs:

- `HOME`: `attack_button` in the lower-left 35%;
- `MATCH_MENU`: `find_match` or `find_match_n` anywhere;
- `OPPONENT`: both `next_button` in the right 35% and `end_battle` in the lower-left 35%;
- `RESULT`: `return_home` in the lower half;
- `BATTLE`: `end_battle` without `next_button`.

For loot, scale the approved `1600x900` reference rectangles:

```python
GOLD_RECT = Rect(35, 105, 235, 165)
ELIXIR_RECT = Rect(35, 165, 235, 220)
DARK_RECT = Rect(35, 220, 235, 275)
```

Segment high-contrast glyphs, sort contours left-to-right, and classify each glyph against `assets/templates/digits/{0..9}.png`. If any glyph is ambiguous or the combined confidence is below `0.85`, return an unreadable resource observation rather than guessing.

- [ ] **Step 8: Verify Task 2 and commit**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\vision tests\main_village\test_assets.py tests\main_village\test_vision.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git add src/autococ/main_village tests/main_village tests/fixtures/main_village
git commit -m "feat: detect main village scenes and opponent loot"
```

Expected: all commands exit `0`.

---

### Task 3: Validated Built-In and Custom Deployment Programs

**Files:**
- Create: `src/autococ/deployment/__init__.py`
- Create: `src/autococ/deployment/models.py`
- Create: `src/autococ/deployment/catalog.py`
- Create: `src/autococ/deployment/executor.py`
- Create: `tests/deployment/test_models.py`
- Create: `tests/deployment/test_catalog.py`
- Create: `tests/deployment/test_executor.py`

**Interfaces:**
- Consumes: `assets/defaults/coords.json`, `assets/defaults/custom_combos.json`, typed `DeviceSession`, `MainVillageAssetRegistry`.
- Produces:
  - discriminated action models for `drop_troop`, `drop_hero`, `drop_spell`, `delay`, `use_ability`;
  - `DeploymentCatalog.load_builtin(name: str, direction: Direction)`;
  - `DeploymentCatalog.load_custom(path: Path, combo_id: str)`;
  - `DeploymentExecutor.execute(program, frame, token)`.

- [ ] **Step 1: Write failing schema tests**

Validate:

- at most `200` actions;
- delay `0..30_000` ms;
- count is `-1` (all remaining) or `1..100`;
- only `@troops`, `@balloons`, `@heroes`, `@rage`, `@freeze`, and `@custom` coordinate references;
- custom points are within the `1600x900` reference viewport;
- unknown actions/fields and missing template names fail;
- `dragon`, `super_dragon`, and `electro_dragon` are the only built-in names.

- [ ] **Step 2: Run schema tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\deployment\test_models.py tests\deployment\test_catalog.py -v
```

Expected: FAIL because deployment models/catalog do not exist.

- [ ] **Step 3: Implement models and catalog**

Parse with strict Pydantic models. Treat `coords.json` as authored for `1600x900`; transform only after a live frame is decoded. Map built-ins to project-owned battle-bar templates:

```python
BUILTIN_ICONS = {
    "dragon": {"troops": "dragon.png", "rage": "no.png", "freeze": "bang.png"},
    "super_dragon": {"troops": "sieurong.png", "rage": "no.png", "freeze": "bang.png"},
    "electro_dragon": {
        "balloons": "ballon.png",
        "troops": "rongdien.png",
        "rage": "no.png",
        "freeze": "bang.png",
    },
}
```

Do not infer missing heroes; a program containing a hero action requires a detected hero slot at execution time.

- [ ] **Step 4: Write failing executor tests**

Use a fake session and synthetic bottom bar. Assert:

- the icon is selected before deployment points are clicked;
- reference points scale from `1600x900` to the decoded frame;
- every click is in bounds;
- missing/low-confidence icons cause zero deployment clicks and raise `DeploymentSafetyError`;
- delay uses `token.wait`;
- cancellation prevents every later action;
- no program may click inside a configured gem-button exclusion rectangle.

- [ ] **Step 5: Run executor tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\deployment\test_executor.py -v
```

Expected: FAIL because the executor is absent.

- [ ] **Step 6: Implement minimal deterministic execution**

Restrict icon search to the bottom 28% of the frame with confidence at least `0.85`. Select the icon center, checkpoint, then execute transformed points in order. Re-capture after horizontal troop-bar swipes; permit at most two bounded bar swipes before failing closed.

- [ ] **Step 7: Verify Task 3 and commit**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\deployment -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git add src/autococ/deployment tests/deployment
git commit -m "feat: validate and execute deployment combos"
```

Expected: all commands exit `0`.

---

### Task 4: Main Village Port and Bounded Farming State Machine

**Files:**
- Create: `src/autococ/main_village/policy.py`
- Create: `src/autococ/main_village/port.py`
- Create: `src/autococ/main_village/engine.py`
- Create: `tests/main_village/test_policy.py`
- Create: `tests/main_village/test_port.py`
- Create: `tests/main_village/test_engine.py`

**Interfaces:**
- Consumes: `MainVillageSettings`, vision observation, deployment catalog/executor, session input, cancellation token.
- Produces:
  - `meets_resource_thresholds(resources, settings) -> bool`
  - production `MainVillageDevicePort`
  - `MainVillageEngine.run(token) -> None`
  - `SafetyStop`

- [ ] **Step 1: Write failing resource-policy tests**

All four persisted thresholds are AND conditions:

```python
return (
    resources.gold >= settings.min_gold
    and resources.elixir >= settings.min_elixir
    and resources.dark_elixir >= settings.min_dark_elixir
    and resources.gold + resources.elixir >= settings.min_gold_elixir_sum
)
```

Test exact boundaries, one failed threshold at a time, and unreadable resources.

- [ ] **Step 2: Run policy tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_policy.py -v
```

Expected: FAIL because the policy is absent.

- [ ] **Step 3: Implement the pure policy**

No ADB, OpenCV, GUI, or filesystem imports are allowed in `policy.py`.

- [ ] **Step 4: Write failing port tests**

A scripted fake frame/session must prove:

- `HOME` clicks only the matched Attack center;
- `MATCH_MENU` clicks only the matched Find-a-Match center;
- a rejected `OPPONENT` clicks only the matched Next center;
- accepted opponents call the validated deployment executor;
- result handling clicks only the matched Return Home center;
- unknown/low-confidence scenes cause zero input;
- every polling wait is cancellation-aware and bounded.

- [ ] **Step 5: Run port tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_port.py -v
```

Expected: FAIL because the port is absent.

- [ ] **Step 6: Implement the screenshot-driven device port**

Capture immediately before every decision. The port receives matched centers from vision; it never uses hard-coded button coordinates. Defaults:

```python
MIN_SCENE_CONFIDENCE = 0.85
POLL_INTERVAL_S = 2.0
NAVIGATION_TIMEOUT_S = 30.0
OPPONENT_TIMEOUT_S = 45.0
BATTLE_RESULT_TIMEOUT_S = 240.0
MAX_OPPONENT_SKIPS = 100
ARMY_RECHECK_S = 15.0
ARMY_WAIT_TIMEOUT_S = 3600.0
```

If `find_match_n` confirms that Find-a-Match is unavailable, use typed Android Back only
from the confidently detected `MATCH_MENU`, then recheck until the bounded army timeout.
No Back action from an unknown scene and no fallback tap is allowed.

- [ ] **Step 7: Write failing engine lifecycle tests**

Use a fake port recording calls. Cover:

- one accepted battle;
- multiple rejected opponents followed by acceptance;
- skip limit reached;
- unknown/low-confidence observations;
- invalid/missing combo;
- army wait and timeout;
- pause and stop at every transition;
- continuous mode runs another cycle only after confirmed return home;
- test-only `max_battles=1` ends deterministically.

- [ ] **Step 8: Run engine tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_engine.py -v
```

Expected: FAIL because the engine is absent.

- [ ] **Step 9: Implement the bounded engine**

Publish stable phase dictionaries through the existing `EventBus`: `home_verified`, `waiting_army`, `matchmaking`, `opponent_skipped`, `opponent_accepted`, `deployment_started`, `battle_wait`, and `returned_home`. Propagate `SafetyStop` so `BotController` enters `ERROR`.

- [ ] **Step 10: Verify Task 4 and commit**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git add src/autococ/main_village tests/main_village
git commit -m "feat: orchestrate main village farming"
```

Expected: all commands exit `0`.

---

### Task 5: Runtime Composition and Working Dashboard Controls

**Files:**
- Create: `src/autococ/runtime.py`
- Modify: `src/autococ/__main__.py`
- Modify: `src/autococ/ui/view_model.py`
- Modify: `src/autococ/ui/app.py`
- Modify: `src/autococ/config/models.py`
- Modify: `tests/config/test_store.py`
- Create: `tests/test_runtime.py`
- Create: `tests/ui/test_runtime_controls.py`
- Modify: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: connected `DeviceSession`, selected mode, snapshotted configuration, `BotController`, Main Village engine factory.
- Produces:
  - `AutomationRuntime.worker(mode, token)`
  - persisted `allow_live_input: bool = False`
  - Start/Pause/Resume/Stop callbacks and dynamic control states.

- [ ] **Step 1: Write failing runtime dispatch tests**

Verify:

- a registered Main Village factory is created once per Start;
- Builder Base and Clan Games raise `UnsupportedModeError`;
- a `SafetyStop` becomes the existing controller `ERROR` event;
- worker receives a deep configuration snapshot.

- [ ] **Step 2: Run runtime tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_runtime.py -v
```

Expected: FAIL because the runtime is absent.

- [ ] **Step 3: Implement mode dispatch**

Keep `BotController` generic. `AutomationRuntime` maps `BotMode` to a factory and invokes exactly one engine instance.

- [ ] **Step 4: Write failing GUI lifecycle tests**

Without constructing a real Tk window, assert:

- Start is disabled without a verified connected session;
- Start is disabled unless `allow_live_input` is checked;
- Start is enabled for connected Main Village only;
- Start calls `controller.start(mode, runtime.worker)`;
- Pause calls `controller.pause`;
- the same control becomes Resume while paused and calls `controller.resume`;
- Stop is non-blocking and calls `controller.stop`;
- closing stops, joins for at most two seconds, then destroys;
- Builder Base/Clan Games display `Chưa triển khai` and cannot start.

- [ ] **Step 5: Run GUI tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\ui\test_runtime_controls.py tests\test_diagnostics.py -v
```

Expected: FAIL because controls remain hard-coded disabled.

- [ ] **Step 6: Implement composition and controls**

Build all paths from the application base directory, reuse the exact connected session, snapshot Pydantic settings with `model_copy(deep=True)`, and render controller state from queued events only. Add the explicit live-input checkbox beside connection settings with a warning that it permits taps/swipes.

- [ ] **Step 7: Verify Task 5 and commit**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\config tests\ui tests\test_runtime.py tests\test_diagnostics.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git add src/autococ tests
git commit -m "feat: wire main village runtime controls"
```

Expected: all commands exit `0`.

---

### Task 6: Safety Regression, Offline Integration, and Operator Documentation

**Files:**
- Create: `tests/integration/test_main_village_offline.py`
- Modify: `README.md`
- Create: `docs/main-village-operator-checklist.md`

**Interfaces:**
- Consumes: the complete Main Village runtime.
- Produces: one fixture-backed end-to-end test, an operator checklist, and verified release gates.

- [ ] **Step 1: Write the offline end-to-end test**

The fake session replays:

```text
HOME -> MATCH_MENU -> OPPONENT below thresholds -> OPPONENT accepted
-> BATTLE -> RESULT -> HOME
```

Assert the exact ordered action log, the transformed deployment coordinates, and that no action intersects the gem exclusion region.

- [ ] **Step 2: Run the integration test and verify RED if a seam is missing**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\integration\test_main_village_offline.py -v
```

Expected before final integration: FAIL only on the missing composition seam; after minimal wiring: PASS.

- [ ] **Step 3: Add the operator checklist**

Document this exact live-validation order:

1. Open MuMu and Clash of Clans at the Main Village home.
2. Connect through the verified dropdown.
3. Leave `Cho phép thao tác trực tiếp` unchecked and verify screenshots/detections.
4. Check live input and run one battle with `max_battles=1`.
5. Verify Attack, Find a Match, loot reading, skip/accept, deployment, result, and Return Home.
6. Stop immediately on any incorrect matched center; retain MuMu and diagnostics.
7. Only after the one-battle gate passes, enable continuous farming.

State clearly that Builder Base, wall execution, and Clan Games remain disabled until their later plans are implemented.

- [ ] **Step 4: Run the complete verification suite**

```powershell
uv lock --check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
git diff --check
```

Expected: every command exits `0`, coverage remains at least `85%`, and no live input is sent by automated tests.

- [ ] **Step 5: Perform read-only MuMu preflight**

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose `
  --diagnostic-output diagnostics\main-village-preflight.png
```

Expected: a `1600x900` PNG and no tap/swipe/package-launch command.

- [ ] **Step 6: Commit documentation and integration coverage**

```powershell
git add README.md docs/main-village-operator-checklist.md tests/integration
git commit -m "test: verify main village runtime offline"
```

---

## Completion Boundary

This plan completes a usable, explicitly armed Main Village automation path for one MuMu instance. It does not claim Version 1 completion. The next plans, in order, are:

1. Builder Base two-stage engine and battle-machine/copter abilities.
2. Shared lowest-level wall upgrade engine with OR triggers and no-gem safeguards.
3. Clan Games supported-task engine.
4. Packaging, one-instance soak testing, and EXE delivery.
