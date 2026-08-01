# Fast Spell Batch and Opponent Retry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Batch-deploy every spell quantity shown as `xN`, speed up deployment input, and retry one unreadable opponent-loot frame before skipping.

**Architecture:** Inject the existing `ResourceDigitReader` into `DeploymentExecutor` behind a small read-only protocol, read the quantity badge relative to the already validated spell-card detection, and use a dedicated 60 ms observed-tap path for exact-count batches. Keep opponent retry in `MainVillageEngine`, where the same opponent remains on screen until the policy decision, and publish one activity event before the second capture.

**Tech Stack:** Python 3.12, OpenCV/NumPy, Pydantic models, pytest, Ruff, mypy, ADB observed-input generation checks.

## Global Constraints

- General troop, siege, hero, and prepared deployment input interval is exactly 80 ms.
- Spell taps inside a readable exact-count batch use exactly 60 ms.
- Wait exactly 500 ms after an exact-count spell batch before the next battle screenshot.
- Unreadable opponent loot gets exactly one retry after 500 ms; readable first loot gets no added delay.
- Never reuse opponent resources across a Next transition.
- An unreadable spell quantity falls back to one cast and a fresh scan; it must never be guessed.
- Preserve `MAX_SPELL_DROPS`, coordinate validation, pause-generation authorization, cancellation checkpoints, and two consecutive empty spell confirmations.

---

### Task 1: Exact spell quantity batching and faster deployment pacing

**Files:**
- Modify: `src/autococ/deployment/executor.py:30-36,78-106,135-146,174-286,551-690`
- Modify: `src/autococ/__main__.py:195-238`
- Test: `tests/deployment/test_executor.py:1-1360`
- Test: `tests/test_runtime.py:190-220`

**Interfaces:**
- Consumes: `ResourceDigitReader.read_roi(frame: NDArray[np.uint8], rect: Rect, *, binary_threshold: int | None = None) -> tuple[int, list[float]] | None`.
- Produces: `SpellCountReader` protocol and `DeploymentExecutor(..., spell_count_reader: SpellCountReader | None = None)`.
- Produces: `_read_spell_count(frame, detection) -> int | None`; returns only `1..MAX_SPELL_DROPS`.
- Produces: exact batch events using the existing `spell_detected` phase once per successfully dispatched spell.

- [ ] **Step 1: Write failing tests for quantity selection and exact batching**

Add a scripted digit reader to `tests/deployment/test_executor.py`:

```python
@dataclass
class ScriptedSpellCountReader:
    readings: deque[tuple[int, list[float]] | None]
    rois: list[Rect] = field(default_factory=list)

    def read_roi(
        self,
        frame: NDArray[np.uint8],
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]] | None:
        del frame, binary_threshold
        self.rois.append(rect)
        return self.readings.popleft()
```

Add tests with existing `battle_frame_provider` helpers:

```python
def test_all_spells_selects_once_and_casts_readable_quantity_before_recapture() -> None:
    # Script one active Freeze frame, then two depleted confirmation frames.
    # Script quantity 4. Assert taps are [freeze_card, target0, target1,
    # target0, target1], capture count is 3, and four spell_detected events exist.
    # Assert the wait sequence contains four 0.06 pacing waits and one 0.5 wait.


def test_spell_count_tries_two_digits_then_one_digit() -> None:
    # Return None for the wide ROI and 4 for the narrow ROI.
    # Assert the returned count is 4 and both ROIs are above the detected card.


def test_all_spells_unreadable_quantity_falls_back_to_one_cast_and_rescan() -> None:
    # Script None for both quantity ROIs.
    # Assert exactly one card/target pair occurs before the next capture.
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest tests/deployment/test_executor.py -k "quantity or selects_once" -q
```

Expected: FAIL because `spell_count_reader`, `_read_spell_count`, exact batching, 60 ms pacing, and the 500 ms confirmation wait do not exist.

- [ ] **Step 3: Add the reader protocol, constructor injection, and quantity geometry**

In `src/autococ/deployment/executor.py`, add:

```python
_DEPLOYMENT_INPUT_INTERVAL_S = 0.08
_SPELL_BATCH_INPUT_INTERVAL_S = 0.06
_SPELL_BATCH_CONFIRM_INTERVAL_S = 0.5
_SPELL_COUNT_BINARY_THRESHOLD = 100


class SpellCountReader(Protocol):
    def read_roi(
        self,
        frame: NDArray[np.uint8],
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]] | None: ...
```

Extend the constructor and add the bounded ROI helper:

```python
def __init__(
    self,
    session: DeviceInput,
    assets: DeploymentAssets,
    *,
    gem_exclusions: Sequence[Rect] = (),
    spell_count_reader: SpellCountReader | None = None,
) -> None:
    self._spell_count_reader = spell_count_reader


def _read_spell_count(
    self,
    frame: NDArray[np.uint8],
    detection: _IconDetection,
) -> int | None:
    if self._spell_count_reader is None:
        return None
    height, width = frame.shape[:2]
    candidates = (
        Rect(detection.rect.right - 42, detection.rect.top - 35,
             detection.rect.right - 2, detection.rect.top - 2),
        Rect(detection.rect.right - 26, detection.rect.top - 35,
             detection.rect.right - 2, detection.rect.top - 2),
    )
    for index, rect in enumerate(candidates):
        if not (0 <= rect.left < rect.right <= width and 0 <= rect.top < rect.bottom <= height):
            continue
        reading = self._spell_count_reader.read_roi(
            frame,
            rect,
            binary_threshold=_SPELL_COUNT_BINARY_THRESHOLD,
        )
        if reading is None:
            continue
        value, _scores = reading
        if 1 <= value <= MAX_SPELL_DROPS and (index == 1 or value >= 10):
            return value
    return None
```

- [ ] **Step 4: Add dedicated rapid observed taps and batch casting**

Refactor the local observed tap in `_execute` without changing the session authorization call:

```python
def observed_tap_with_interval(
    point: Point,
    observation_generation: int,
    interval_s: float,
) -> bool:
    nonlocal has_tapped
    if has_tapped:
        token.checkpoint()
        token.wait(interval_s)
    token.checkpoint()
    dispatched = self._session.tap_observed(
        token,
        point.x,
        point.y,
        observation_generation=observation_generation,
    )
    if dispatched:
        has_tapped = True
    return dispatched

def paced_observed_tap(point: Point, generation: int) -> bool:
    return observed_tap_with_interval(point, generation, _DEPLOYMENT_INPUT_INTERVAL_S)

def rapid_spell_tap(point: Point, generation: int) -> bool:
    return observed_tap_with_interval(point, generation, _SPELL_BATCH_INPUT_INTERVAL_S)
```

Pass both callables to `_deploy_all_spells`. In `_deploy_all_spells`, after selecting the active card, call `_read_spell_count`. If it returns a count, reject `drop_count + count > MAX_SPELL_DROPS` before input, select the card once, then dispatch `count` target taps through `rapid_spell_tap`, cycling the family target index and publishing/incrementing only after successful taps. On a rejected tap, stop the batch and recapture so the next badge supplies the remaining count. After any attempted exact batch, call `token.wait(_SPELL_BATCH_CONFIRM_INTERVAL_S)` before the outer loop recaptures. Preserve the existing single-cast branch unchanged when count is `None`.

- [ ] **Step 5: Compose the existing digit reader into the executor**

Update `src/autococ/__main__.py`:

```python
executor = DeploymentExecutor(
    session,
    assets,
    gem_exclusions=MAIN_VILLAGE_GEM_EXCLUSIONS,
    spell_count_reader=resource_reader,
)
```

Update `tests/test_runtime.py` to assert the repository factory accepts this composition without new assets or dependencies.

- [ ] **Step 6: Run Task 1 tests and verify GREEN**

Run:

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest tests/deployment/test_executor.py tests/test_runtime.py -q
.\.venv\Scripts\ruff.exe check src/autococ/deployment/executor.py src/autococ/__main__.py tests/deployment/test_executor.py tests/test_runtime.py
.\.venv\Scripts\mypy.exe src/autococ/deployment/executor.py src/autococ/__main__.py
```

Expected: all selected tests pass; Ruff and mypy report no issues.

- [ ] **Step 7: Commit Task 1**

```powershell
git add src/autococ/deployment/executor.py src/autococ/__main__.py tests/deployment/test_executor.py tests/test_runtime.py
git commit -m "fix: batch exact spell quantities"
```

---

### Task 2: Retry one unreadable opponent-loot observation

**Files:**
- Modify: `src/autococ/main_village/engine.py:20-69,180-205`
- Modify: `src/autococ/activity_log.py:17-27,147-226`
- Test: `tests/main_village/test_engine.py:20-560`
- Test: `tests/test_activity_log.py`

**Interfaces:**
- Consumes: `MainVillageDevicePort.observe(token) -> MainObservation`, which already captures and recognizes one fresh screenshot.
- Produces: `MainVillagePort.observe(token) -> MainObservation` protocol method.
- Produces: event phase `opponent_resource_retry` rendered as `Tài nguyên chưa đọc được, đang đọc lại lần 2`.

- [ ] **Step 1: Write failing engine and activity-log tests**

Extend `FakePort` with an `observe` method that records `observe` and pops one observation. Add:

```python
def test_unreadable_opponent_is_retried_once_before_acceptance() -> None:
    # Initial opponent has unreadable resources; fresh observation meets thresholds.
    # Call _run_opponent_search with the initial observation.
    # Assert calls == ["observe"], waits == [0.5], and no skip_opponent call.
    # Assert opponent_resource_retry then opponent_accepted were published.


def test_two_unreadable_opponent_frames_are_skipped_without_old_values() -> None:
    # Initial and retry observations are unreadable, followed by departure.
    # Assert exactly one observe, one skip, and skip details contain unreadable values.


def test_readable_opponent_has_no_retry_delay() -> None:
    # Initial observation meets thresholds.
    # Assert no observe call and no 0.5 wait.
```

Add an activity-log case asserting:

```python
assert format_event(
    BotEvent(
        state=BotState.RUNNING,
        message="Main Village opponent_resource_retry",
        details={"phase": "opponent_resource_retry"},
    )
) == "Tài nguyên chưa đọc được, đang đọc lại lần 2"
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest tests/main_village/test_engine.py tests/test_activity_log.py -k "retry or unreadable_opponent" -q
```

Expected: FAIL because the engine neither waits nor observes a second frame and the log phase is unknown.

- [ ] **Step 3: Add one bounded retry in the engine**

Add to `MainVillagePort`:

```python
def observe(self, token: CancellationToken) -> MainObservation: ...
```

Add the constant:

```python
OPPONENT_RESOURCE_RETRY_INTERVAL_S = 0.5
```

At the start of each `_run_opponent_search` iteration, after requiring the opponent scene and before deriving `details`, add:

```python
if not opponent.resources.is_readable:
    self._publish("opponent_resource_retry")
    token.wait(OPPONENT_RESOURCE_RETRY_INTERVAL_S)
    opponent = self._port.observe(token)
    self._require_scene(opponent, MainScene.OPPONENT)
```

Then calculate `details` and thresholds only from the final `opponent` variable. Do not retain or merge fields from the first observation.

- [ ] **Step 4: Add Vietnamese activity text**

Add to `_MAIN_VILLAGE_PHASES` in `src/autococ/activity_log.py`:

```python
"opponent_resource_retry": "Tài nguyên chưa đọc được, đang đọc lại lần 2",
```

- [ ] **Step 5: Run Task 2 tests and verify GREEN**

Run:

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest tests/main_village/test_engine.py tests/test_activity_log.py -q
.\.venv\Scripts\ruff.exe check src/autococ/main_village/engine.py src/autococ/activity_log.py tests/main_village/test_engine.py tests/test_activity_log.py
.\.venv\Scripts\mypy.exe src/autococ/main_village/engine.py src/autococ/activity_log.py
```

Expected: all selected tests pass; Ruff and mypy report no issues.

- [ ] **Step 6: Commit Task 2**

```powershell
git add src/autococ/main_village/engine.py src/autococ/activity_log.py tests/main_village/test_engine.py tests/test_activity_log.py
git commit -m "fix: retry unreadable opponent loot"
```

---

### Task 3: Whole-flow verification and handoff

**Files:**
- Verify: all source and test files changed in Tasks 1 and 2
- Verify: `docs/superpowers/specs/2026-08-01-fast-spell-batch-opponent-retry-design.md`

**Interfaces:**
- Consumes: committed Task 1 and Task 2 behavior.
- Produces: a reviewable branch with no uncommitted changes.

- [ ] **Step 1: Run all deployment and Main Village tests**

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest tests/deployment tests/main_village tests/integration/test_main_village_offline.py tests/test_activity_log.py tests/test_runtime.py -q
```

Expected: all selected tests pass; only the established Windows symlink test may be skipped when the full suite runs.

- [ ] **Step 2: Run the complete project verification**

```powershell
$env:PYTHONPATH=(Resolve-Path '.\src').Path
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe src
git diff --check
git status --short
```

Expected: complete pytest suite passes, Ruff says `All checks passed!`, mypy reports no issues, diff check is empty, and status is clean.

- [ ] **Step 3: Review acceptance criteria against the branch diff**

Confirm from tests and code that readable `x4` causes one card selection and four target taps; 60 ms/80 ms/500 ms values are exact; unreadable quantities fall back; two empty scans and the maximum-drop guard remain; unreadable opponent loot gets one retry without stale-value reuse.

- [ ] **Step 4: Commit any verification-only corrections**

If verification required a correction, first add a regression test that fails for that correction, implement only the correction, rerun its focused suite, then commit the exact touched files with:

```powershell
git commit -m "test: complete fast deployment verification"
```

If no correction was required, create no empty commit.
