# Main Village All-Spells, Hero Abilities, and Session Loot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Main Village deploy every active spell, activate each deployed living hero once after two seconds, show actual cumulative loot for the current run, and use a one-battle checkbox whose unchecked state runs continuously.

**Architecture:** Keep the deployment program declarative, but execute the `"all"` spell and ability sentinels through fresh screenshots because battle-bar state changes after every tap. Keep opponent available-loot OCR separate from result-loot OCR, accumulate trusted result values inside one `MainVillageEngine.run()` call, and publish structured events that the UI and activity journal consume. Reuse only project-owned templates copied from the reference tool; never import its compiled `.pyd` modules.

**Tech Stack:** Python 3.12, Pydantic 2, OpenCV/NumPy, CustomTkinter, pytest, Ruff, mypy, ADB/uiautomator2 through the existing `DeviceSession` boundary.

## Global Constraints

- Preserve the execution order: troops → all siege → all heroes → all spells → cancellation-aware `2_000` ms delay → all deployed hero abilities.
- The exact spell allowlist is `totem.png`, `bang.png`, `no.png`, `dongdat.png`, `hoisinh.png`, `frost_spell.png`, `healing_spell.png`, `lightning_spell.png`, `earthquake_spell.png`, `haste_spell.png`, `clone_spell.png`, `invis_spell.png`, `poison_spell.png`, `bat_spell.png`, `skeleton_spell.png`, `jump_spell.png`, and `overgrownth_spell.png`.
- All-spell scanning is allowlist-only, fresh-frame, left-to-right, HSV-active-card checked, center-deduplicated, cancellation-aware, and capped at exactly 20 successful drops.
- `bang.png` and `frost_spell.png` use `@freeze` when present; every other spell uses `@rage`; repeated spell copies cycle through the validated target points.
- Never tap a grey/depleted spell, a hero not deployed by this execution, an unsafe/out-of-bounds point, or a gem-exclusion rectangle.
- Actual result loot is never substituted with the opponent's available-loot values; an unreadable result contributes zero and emits a warning.
- Session totals reset at the start of every Main Village `run()` and contain only cumulative Gold, Elixir, Dark Elixir, and completed readable-result count for that run.
- Checkbox text is exactly `Chỉ chạy 1 trận rồi dừng`; checked saves `max_battles_per_run = 1`, unchecked saves `0`, and the default is unchecked.
- Existing custom named spell and named ability actions remain valid.
- User-facing activity messages are Vietnamese and do not expose raw OpenCV/OCR/ADB exceptions.
- Every production change follows RED → observed failure → GREEN → regression tests; no production code is written before its failing test.
- Required final checks: full pytest suite, Ruff, mypy, `git diff --check`, and one live MuMu acceptance run at 1600×900.

---

## File Map

- `src/autococ/deployment/models.py`: allow the spell sentinel `"all"`.
- `src/autococ/deployment/catalog.py`: build the new built-in action order without treating `"all"` as a filename.
- `src/autococ/main_village/assets.py`: own the exact spell and result-resource icon allowlists.
- `src/autococ/deployment/executor.py`: dynamic spell rescans, active-card classification, deployed-hero tracking, and one-shot ability activation.
- `src/autococ/main_village/models.py`: immutable result-resource and session-total value objects.
- `src/autococ/main_village/vision.py`: icon-anchored actual-result resource OCR.
- `src/autococ/main_village/port.py`: fresh result capture and detailed deployment event bridge.
- `src/autococ/main_village/engine.py`: per-run accumulator and continuous/one-battle event flow.
- `src/autococ/config/models.py`, `src/autococ/ui/view_model.py`, `src/autococ/ui/app.py`: default, checkbox mapping, and transient session-total display.
- `src/autococ/activity_log.py`: Vietnamese deployment and loot messages.
- `src/autococ/__main__.py`: wire result reader and retain the existing `0 => continuous` factory mapping.

### Task 1: Spell Sentinel, Exact Assets, and Built-In Program

**Files:**
- Modify: `src/autococ/deployment/models.py`
- Modify: `src/autococ/deployment/catalog.py`
- Modify: `src/autococ/main_village/assets.py`
- Test: `tests/deployment/test_models.py`
- Test: `tests/deployment/test_catalog.py`
- Test: `tests/main_village/test_assets.py`

**Interfaces:**
- Produces: `MainVillageAssetRegistry.deployment_spell_templates() -> dict[str, NDArray[np.uint8]]`.
- Produces: built-ins whose final actions are `DropSiegeAction(all)`, `DropHeroAction(all)`, `DropSpellAction(all, @rage)`, `DelayAction(2_000)`, and `UseAbilityAction(all)`.
- Consumes: existing project-owned `deployment_template(filename)` loader and coordinate sets.

- [ ] **Step 1: Write failing schema, catalog, and asset tests**

```python
def test_all_is_the_only_spell_sentinel() -> None:
    action = DropSpellAction(type="drop_spell", spell_name="all", coords="@rage")
    assert action.spell_name == "all"
    with pytest.raises(ValidationError):
        DropSpellAction(type="drop_spell", spell_name="../all", coords="@rage")


def test_builtin_ends_with_dynamic_spell_and_ability_pass(catalog: DeploymentCatalog) -> None:
    program = catalog.load_builtin("electro_dragon", Direction.TOP_LEFT)
    assert [action.type for action in program.actions][-5:] == [
        "drop_siege", "drop_hero", "drop_spell", "delay", "use_ability"
    ]
    spell, delay, ability = program.actions[-3:]
    assert isinstance(spell, DropSpellAction) and spell.spell_name == "all"
    assert spell.coords == "@rage"
    assert isinstance(delay, DelayAction) and delay.time_ms == 2_000
    assert isinstance(ability, UseAbilityAction) and ability.hero_name == "all"


def test_spell_registry_is_the_exact_project_allowlist(registry: MainVillageAssetRegistry) -> None:
    assert tuple(registry.deployment_spell_templates()) == SPELL_TEMPLATE_FILENAMES
    assert len(SPELL_TEMPLATE_FILENAMES) == 17
```

- [ ] **Step 2: Run the focused tests and observe RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/deployment/test_models.py tests/deployment/test_catalog.py tests/main_village/test_assets.py -q`

Expected: FAIL because `"all"` is rejected, built-ins still contain two fixed spells, and the spell registry API does not exist.

- [ ] **Step 3: Add the exact spell interface and program**

```python
# deployment/models.py
@field_validator("spell_name")
@classmethod
def validate_spell_name(cls, value: str) -> str:
    return value if value == "all" else _validate_template_name(value)


# main_village/assets.py
SPELL_TEMPLATE_FILENAMES = (
    "totem.png", "bang.png", "no.png", "dongdat.png", "hoisinh.png",
    "frost_spell.png", "healing_spell.png", "lightning_spell.png",
    "earthquake_spell.png", "haste_spell.png", "clone_spell.png",
    "invis_spell.png", "poison_spell.png", "bat_spell.png",
    "skeleton_spell.png", "jump_spell.png", "overgrownth_spell.png",
)

def deployment_spell_templates(self) -> dict[str, NDArray[np.uint8]]:
    return {name: self.deployment_template(name) for name in SPELL_TEMPLATE_FILENAMES}
```

In `DeploymentCatalog.load_builtin()`, replace the fixed Rage/Freeze loop with one `DropSpellAction(spell_name="all", coords="@rage")`, `DelayAction(time_ms=2_000)`, and `UseAbilityAction(hero_name="all")`. Make `_template_names()` omit only the spell sentinel while continuing to validate named custom spells.

- [ ] **Step 4: Run focused and neighboring tests GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/deployment/test_models.py tests/deployment/test_catalog.py tests/main_village/test_assets.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/autococ/deployment/models.py src/autococ/deployment/catalog.py src/autococ/main_village/assets.py tests/deployment/test_models.py tests/deployment/test_catalog.py tests/main_village/test_assets.py
git commit -m "feat: define dynamic all-spell program"
```

### Task 2: Fresh-Frame All-Spell Deployment and Hero Ability Pass

**Files:**
- Modify: `src/autococ/deployment/executor.py`
- Modify: `src/autococ/main_village/port.py`
- Test: `tests/deployment/test_executor.py`
- Test: `tests/main_village/test_port.py`

**Interfaces:**
- Consumes: `DeploymentAssets.deployment_spell_templates()` from Task 1.
- Produces: `DeploymentEventObserver = Callable[[str, Mapping[str, object]], None]`.
- Produces: `DeploymentExecutor.execute(program, frame, token, action_observer=None, event_observer=None) -> None`.
- Produces: structured phases `spell_rescan_started`, `spell_detected`, `spell_slots_depleted`, `hero_ability_wait`, `hero_ability_completed`, and `deployment_safety_failed`.

- [ ] **Step 1: Add failing sequential-frame tests**

Use a scripted fake session whose `capture_png()` returns three decodable frames: Haste active, Haste active, then all spell cards grey. Assert two Haste select/target pairs, no taps for grey Rage/Freeze, and event payloads `{spell_name: "haste_spell.png", drop_number: 1|2}` followed by `{drop_count: 2}`. Add separate tests for two templates at one center being deduplicated, distinct cards sorted left-to-right, the `bang.png`/`frost_spell.png` target selection, cyclic `@rage` targets, decode failure, cancellation, unsafe targets, and an active slot after the twentieth drop.

```python
executor.execute(program_with_all_spell, initial_frame, token, event_observer=record_event)
assert session.taps == [haste_center, rage_1, haste_center, rage_2]
assert events[-1] == ("spell_slots_depleted", {"drop_count": 2})

with pytest.raises(DeploymentSafetyError, match="20"):
    executor.execute(program_with_all_spell, active_for_21_frames, token)
```

For abilities, script two heroes as successfully deployed, keep one colored and one grey on the fresh post-delay frame, then assert `2.0` appears exactly once in token waits and only the colored hero center is tapped once after that wait.

```python
assert token.waits.count(2.0) == 1
assert ability_taps == [living_hero_center]
assert events[-1] == ("hero_ability_completed", {"activated": 1, "skipped": 1})
```

- [ ] **Step 2: Run the executor/port tests and observe RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/deployment/test_executor.py tests/main_village/test_port.py -q`

Expected: FAIL because the executor has no fresh capture path, no spell templates, no deployed-hero record, and no detailed observer.

- [ ] **Step 3: Implement the minimal dynamic executor**

```python
DeploymentEventObserver = Callable[[str, Mapping[str, object]], None]
MAX_SPELL_DROPS = 20
ACTIVE_CARD_MIN_SATURATION = 50
ACTIVE_CARD_MIN_COLORED_FRACTION = 0.20

@dataclass(frozen=True, slots=True)
class _IconDetection:
    name: str
    center: Point
    rect: Rect
```

Extend `DeviceInput` with `capture_png()`. Extend `DeploymentAssets` with `deployment_spell_templates()`. Special-case `DropSpellAction(spell_name="all")` and `UseAbilityAction(hero_name="all")` so `_prepare()` validates their assets and points but does not freeze their centers from the initial frame.

Implement five private methods with cancellation checkpoints before every capture, wait, and input: `_capture_frame(self, token) -> NDArray[np.uint8]`, `_active_spell_slots(self, frame, token) -> tuple[_IconDetection, ...]`, `_is_colored_active_card(self, frame, rect) -> bool`, `_deploy_all_spells(self, action, program, token, paced_tap, observer) -> None`, and `_activate_deployed_heroes(self, deployed, token, paced_tap, observer) -> None`.

Detection is restricted to the existing bottom-bar crop, uses allowlisted templates, includes rectangles, deduplicates overlapping centers, rejects ambiguous distinct matches, filters HSV-grey cards, and sorts by `center.x`. Record a hero only after both its card and at least one validated deployment point were tapped. For `UseAbilityAction(all)`, capture once, classify each recorded rectangle, and tap each still-active center once from left to right.

In `MainVillageDevicePort.deploy()`, forward details without changing the existing category observer:

```python
event_observer=lambda phase, details: self._publish(phase, **details)
```

- [ ] **Step 4: Run focused tests GREEN and executor regressions**

Run: `.\.venv\Scripts\python.exe -m pytest tests/deployment/test_executor.py tests/main_village/test_port.py -q`

Expected: PASS with Haste x2 depleted, no grey-slot taps, one post-2-second living-hero tap, and all safety cases fail closed.

- [ ] **Step 5: Commit**

```powershell
git add src/autococ/deployment/executor.py src/autococ/main_village/port.py tests/deployment/test_executor.py tests/main_village/test_port.py
git commit -m "feat: rescan all spells and activate heroes"
```

### Task 3: Actual Result-Resource OCR and Strict Port Boundary

**Files:**
- Modify: `src/autococ/main_village/models.py`
- Modify: `src/autococ/main_village/assets.py`
- Modify: `src/autococ/main_village/vision.py`
- Modify: `src/autococ/main_village/port.py`
- Test: `tests/main_village/test_models.py`
- Test: `tests/main_village/test_assets.py`
- Test: `tests/main_village/test_vision.py`
- Test: `tests/main_village/test_port.py`
- Create during acceptance: `tests/fixtures/main_village/result_1600x900.png`

**Interfaces:**
- Produces: immutable `ResultResources(gold: int | None, elixir: int | None, dark_elixir: int | None, confidence: float)` with `unreadable()` and `is_readable`.
- Produces: `ResultResourceReader.read(frame: NDArray[np.uint8]) -> ResultResources`.
- Produces: `MainVillageVision.read_result_resources(png: bytes) -> ResultResources`.
- Produces: `MainVillagePort.read_result_resources(token: CancellationToken) -> ResultResources`.

- [ ] **Step 1: Write failing model and synthetic icon-anchor tests**

Build a synthetic 1600×900 result panel in the test from project-owned `icon_gold.png`, `icon_elixir.png`, `icon_de.png`, and existing digit templates. Place each number immediately to the right of its icon; verify the reader returns all three exact values. Add low-confidence, duplicate-anchor, missing-anchor, negative/invalid, and opponent-frame tests.

```python
result = reader.read(synthetic_result_frame(123_456, 234_567, 3_456))
assert result == ResultResources(123_456, 234_567, 3_456, pytest.approx(0.9))
assert result.is_readable

assert not reader.read(frame_without_dark_icon).is_readable
```

Port tests must prove it captures once, re-observes that same PNG as confirmed `MainScene.RESULT`, then reads that exact PNG; a HOME or low-confidence scene raises `SafetyStop` before returning any number.

- [ ] **Step 2: Run the result-reader tests and observe RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/main_village/test_models.py tests/main_village/test_assets.py tests/main_village/test_vision.py tests/main_village/test_port.py -q`

Expected: FAIL because result resources and icon-anchored reader APIs do not exist.

- [ ] **Step 3: Implement the separate result reader**

```python
@dataclass(frozen=True, slots=True)
class ResultResources:
    gold: int | None
    elixir: int | None
    dark_elixir: int | None
    confidence: float

    @property
    def is_readable(self) -> bool:
        return (
            self.gold is not None and self.gold >= 0
            and self.elixir is not None and self.elixir >= 0
            and self.dark_elixir is not None and self.dark_elixir >= 0
        )
```

Expose result icons from `MainVillageAssetRegistry` using the exact mapping `{"gold": "icon_gold.png", "elixir": "icon_elixir.png", "dark_elixir": "icon_de.png"}`. Refactor `ResourceDigitReader._read_rect()` into a reusable `read_roi(frame, rect)` method without changing opponent OCR behavior. `ResultResourceReader` matches each icon only in the bounded result-panel region, rejects missing/duplicate/low-confidence anchors, derives the number ROI to the icon's right using named constants, and accepts only when all values clear the confidence gate.

`MainVillageVision.read_result_resources()` decodes once and delegates. `MainVillageDevicePort.read_result_resources()` captures once, verifies `RESULT` through `observe(png)`, then calls `read_result_resources(png)` on that same payload. Never access `MainObservation.resources` in this path.

- [ ] **Step 4: Run result OCR tests GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/main_village/test_models.py tests/main_village/test_assets.py tests/main_village/test_vision.py tests/main_village/test_port.py -q`

Expected: PASS, including explicit proof that opponent available loot is never returned as result loot.

- [ ] **Step 5: Commit**

```powershell
git add src/autococ/main_village/models.py src/autococ/main_village/assets.py src/autococ/main_village/vision.py src/autococ/main_village/port.py tests/main_village/test_models.py tests/main_village/test_assets.py tests/main_village/test_vision.py tests/main_village/test_port.py
git commit -m "feat: read actual main village result loot"
```

### Task 4: Per-Run Loot Accumulator and Continuous Battle Flow

**Files:**
- Modify: `src/autococ/main_village/models.py`
- Modify: `src/autococ/main_village/engine.py`
- Modify: `src/autococ/__main__.py`
- Test: `tests/main_village/test_engine.py`
- Test: `tests/test_runtime.py`

**Interfaces:**
- Consumes: `MainVillagePort.read_result_resources(token) -> ResultResources` from Task 3.
- Produces: `SessionLoot(gold: int, elixir: int, dark_elixir: int, completed_battles: int)` and `SessionLoot.add(result) -> SessionLoot`.
- Produces: events `run_started`, `session_loot_updated`, and `result_loot_unreadable`.

- [ ] **Step 1: Write failing engine tests**

Extend `FakePort` with a queue of `ResultResources` and `read_result_resources()`. Assert the call occurs after confirmed RESULT and before `return_home`; two readable battles publish cumulative totals; unreadable results add nothing; a second `run()` starts again at zero; and `continuous=True, max_battles=None` begins the next HOME→MATCH cycle until cancellation.

```python
assert port.calls[result_index + 1] == "read_result_resources"
assert port.calls[result_index + 2] == "return_home"
assert totals == [
    {"gold": 100, "elixir": 200, "dark_elixir": 3, "completed_battles": 1},
    {"gold": 150, "elixir": 225, "dark_elixir": 4, "completed_battles": 2},
]
```

- [ ] **Step 2: Run engine/runtime tests and observe RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/main_village/test_engine.py tests/test_runtime.py -q`

Expected: FAIL because the engine port and session accumulator do not exist.

- [ ] **Step 3: Implement the accumulator at the state-machine boundary**

```python
@dataclass(frozen=True, slots=True)
class SessionLoot:
    gold: int = 0
    elixir: int = 0
    dark_elixir: int = 0
    completed_battles: int = 0

    def add(self, result: ResultResources) -> "SessionLoot":
        if not result.is_readable:
            return self
        assert result.gold is not None and result.elixir is not None
        assert result.dark_elixir is not None
        return SessionLoot(
            self.gold + result.gold,
            self.elixir + result.elixir,
            self.dark_elixir + result.dark_elixir,
            self.completed_battles + 1,
        )
```

Initialize `session_loot = SessionLoot()` inside `run()`, publish `run_started` with `one_battle=self._max_battles == 1`, then after `_require_scene(result, RESULT)` call `read_result_resources()` before `return_home()`. Publish cumulative numeric details only for readable values, otherwise `result_loot_unreadable`. Preserve the current exit rules: `max_battles=1` stops after return home; `max_battles=None` with `continuous=True` loops.

Wire `ResultResourceReader` in `build_main_village_factory()` without changing the existing mapping from `settings.max_battles_per_run == 0` to continuous mode.

- [ ] **Step 4: Run engine/runtime tests GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/main_village/test_engine.py tests/test_runtime.py -q`

Expected: PASS with accumulation, reset, warning, one-battle stop, and continuous next cycle all proven.

- [ ] **Step 5: Commit**

```powershell
git add src/autococ/main_village/models.py src/autococ/main_village/engine.py src/autococ/__main__.py tests/main_village/test_engine.py tests/test_runtime.py
git commit -m "feat: accumulate actual loot per run"
```

### Task 5: One-Battle Checkbox, Session Totals, and Vietnamese Logs

**Files:**
- Modify: `src/autococ/config/models.py`
- Modify: `src/autococ/ui/view_model.py`
- Modify: `src/autococ/ui/app.py`
- Modify: `src/autococ/activity_log.py`
- Test: `tests/config/test_store.py`
- Test: `tests/ui/test_view_model.py`
- Test: `tests/ui/test_runtime_controls.py`
- Test: `tests/test_activity_log.py`

**Interfaces:**
- Produces: `DashboardViewModel.set_one_battle_only(checked: bool) -> None`.
- Consumes: Task 2 deployment phases and Task 4 `run_started`/loot phases.
- UI state is transient; only `max_battles_per_run` is persisted.

- [ ] **Step 1: Write failing config, UI, and log tests**

```python
assert MainVillageSettings().max_battles_per_run == 0
view_model.set_one_battle_only(True)
assert view_model.config.main_village.max_battles_per_run == 1
view_model.set_one_battle_only(False)
assert view_model.config.main_village.max_battles_per_run == 0
```

Build the app without a real Tk window using existing fakes. Assert the numeric entry is absent, a checkbox with exact text exists, persisted positive values render checked, and saving normalizes them to `1`. Feed `run_started` and `session_loot_updated` events through the bounded event drain and assert the visible total resets to zero then displays the cumulative values.

Add formatter assertions for every new phase, including spell name/drop number, spell total, two-second wait, activated/skipped hero counts, cumulative Gold/Elixir/Dark Elixir, unreadable-result warning, and one-battle/continuous start mode.

- [ ] **Step 2: Run UI/log tests and observe RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/config/test_store.py tests/ui/test_view_model.py tests/ui/test_runtime_controls.py tests/test_activity_log.py -q`

Expected: FAIL because the default is `1`, the numeric entry still exists, session totals are not rendered, and the new phases have no Vietnamese mappings.

- [ ] **Step 3: Implement checkbox and transient totals**

```python
def set_one_battle_only(self, checked: bool) -> None:
    self.set_max_battles_per_run(1 if checked else 0)
```

Change `MainVillageSettings.max_battles_per_run` default to `0`. Replace the entry with a `BooleanVar`/checkbox labeled exactly `Chỉ chạy 1 trận rồi dừng`; initialize it with `config.max_battles_per_run > 0`, and save through `set_one_battle_only()`.

Add a `Tài nguyên phiên` display containing only cumulative Gold, Elixir, and Dark Elixir. Reset its transient values on `run_started` and immediately before a successful Main Village Start. Apply `session_loot_updated` details during event draining; do not write totals into `AppConfig`.

Map all structured events in `activity_log.py` to concise Vietnamese strings. Format resource integers with dot thousands separators and keep raw exception text out of action instructions.

- [ ] **Step 4: Run focused tests GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/config/test_store.py tests/ui/test_view_model.py tests/ui/test_runtime_controls.py tests/test_activity_log.py -q`

Expected: PASS with unchecked default, exact checkbox semantics, reset/update display, and Vietnamese application/file logs.

- [ ] **Step 5: Commit**

```powershell
git add src/autococ/config/models.py src/autococ/ui/view_model.py src/autococ/ui/app.py src/autococ/activity_log.py tests/config/test_store.py tests/ui/test_view_model.py tests/ui/test_runtime_controls.py tests/test_activity_log.py
git commit -m "feat: add one-battle control and session totals"
```

### Task 6: Full Verification and Live MuMu Acceptance

**Files:**
- Modify only if live evidence exposes a tested defect: the owning source/test files above.
- Create from a real result screen: `tests/fixtures/main_village/result_1600x900.png`.
- Modify: `README.md` only if launch/control text is now stale.

**Interfaces:**
- Consumes all previous tasks; produces a release-ready branch with real 1600×900 result evidence.

- [ ] **Step 1: Run static and automated verification**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git diff --check main...HEAD
```

Expected: 0 failures; the existing Windows symlink test may remain the single documented skip.

- [ ] **Step 2: Run one controlled live battle**

Open Clash of Clans in the verified MuMu endpoint at 1600×900, select Main Village, leave `Chỉ chạy 1 trận rồi dừng` checked for this calibration run, enable live input, and start. Verify the log shows spell re-scan, all Haste copies reach x0, every deployed living hero receives one ability tap two seconds after the final spell, and the result screen is reached without an unsafe input.

- [ ] **Step 3: Capture and lock actual-result evidence**

At the confirmed result screen, use the existing capture path to save the exact 1600×900 PNG as `tests/fixtures/main_village/result_1600x900.png`. Add a fixture-backed test asserting its three displayed result values and confidence. If it fails, write that failing assertion first, make the smallest ROI/threshold correction in `ResultResourceReader`, then rerun all Task 3 tests before proceeding.

- [ ] **Step 4: Verify continuous mode and Stop**

Uncheck `Chỉ chạy 1 trận rồi dừng`, start again, and verify the result total updates with actual collected values, Return Home occurs, army readiness is checked, and the next matchmaking cycle starts. Press Stop during a wait and confirm the UI remains responsive and no later taps occur.

- [ ] **Step 5: Re-run the complete gate and commit evidence**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git diff --check main...HEAD
git add tests/fixtures/main_village/result_1600x900.png tests/main_village/test_vision.py README.md
git commit -m "test: verify main village session farming"
```

Expected: all automated checks pass and the live acceptance observations match the approved design.

## Plan Self-Review

- Spec coverage: all 17 spells, dynamic rescans, grey-card rejection, alias deduplication, target routing, 20-drop ceiling, two-second one-shot hero abilities, actual result loot, session reset/accumulation, checkbox mapping/default, continuous loop, Stop cancellation, Vietnamese logs, and live acceptance are each assigned to a task.
- Placeholder scan: the plan contains no placeholder instruction or unspecified error-handling step. The only three-dot tokens are valid Git revision ranges in verification commands.
- Type consistency: Task 1 produces `deployment_spell_templates`; Task 2 consumes it. Task 3 produces `ResultResources` and `read_result_resources`; Task 4 consumes both and produces session events. Task 5 consumes those exact events. `max_battles_per_run` remains an integer throughout.
