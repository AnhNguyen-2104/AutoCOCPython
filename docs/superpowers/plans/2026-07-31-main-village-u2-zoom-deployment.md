# Main Village uiautomator2 Zoom Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the sample tool's bounded uiautomator2 zoom behavior and deploy Main Village units reliably in troops, siege, heroes, spells order.

**Architecture:** A serial-scoped gesture adapter owns cached uiautomator2 devices, while `DeviceSession` authorizes pinch gestures through the existing pause/stop/revoke input lease. The Main Village port zooms twice, settles, recaptures and revalidates the scene before passing the post-zoom frame to a deterministic executor that offsets only boundary deployment points and paces every input.

**Tech Stack:** Python 3.12, uiautomator2 3.x, Pydantic 2, OpenCV, pytest, mypy, Ruff.

## Global Constraints

- Add `uiautomator2>=3.5,<4`; do not load the sample tool's `.pyd` files.
- Call `pinch_in(percent=80, steps=10)` twice on the selected MuMu ADB serial.
- Cache each u2 connection for at most 1,800 seconds and reconnect only once after failure.
- Wait 350 ms between pinches and 1 second after the second pinch.
- Recapture and reconfirm an opponent or battle scene after zoom; never deploy from the pre-zoom frame.
- Deploy in troops, siege, heroes, spells order.
- Shift only built-in troop, siege and hero points 24 reference pixels outward; preserve spell and custom points.
- Wait 120 ms between consecutive deployment input events.
- Keep cancellation, input revocation, gem exclusion and fail-closed template checks active.
- Tests must not require a live emulator.

---

### Task 1: Serial-scoped uiautomator2 gesture adapter

**Files:**
- Create: `src/autococ/adb/gestures.py`
- Create: `tests/adb/test_gestures.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Consumes: `uiautomator2.connect(serial)` and `time.monotonic()`.
- Produces: `GestureError`, `GestureDevice`, `GestureConnector`, and `UiautomatorGestureAdapter.pinch_in(serial: str, *, percent: int = 80, steps: int = 10) -> None`.

- [ ] **Step 1: Write failing adapter tests**

```python
class FakeDevice:
    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.calls: list[tuple[int, int]] = []

    def pinch_in(self, percent: int, steps: int) -> object:
        self.calls.append((percent, steps))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("u2 failed")
        return True


def test_pinch_uses_exact_sample_tool_defaults_and_selected_serial() -> None:
    devices = {"127.0.0.1:16384": FakeDevice()}
    connected: list[str] = []
    adapter = UiautomatorGestureAdapter(
        connector=lambda serial: connected.append(serial) or devices[serial],
        clock=lambda: 10.0,
    )

    adapter.pinch_in("127.0.0.1:16384")

    assert connected == ["127.0.0.1:16384"]
    assert devices["127.0.0.1:16384"].calls == [(80, 10)]


def test_connection_is_reused_until_1800_seconds_then_replaced() -> None:
    now = [0.0]
    created: list[FakeDevice] = []

    def connect(_serial: str) -> FakeDevice:
        device = FakeDevice()
        created.append(device)
        return device

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: now[0])
    adapter.pinch_in("serial")
    now[0] = 1_799.0
    adapter.pinch_in("serial")
    now[0] = 1_800.0
    adapter.pinch_in("serial")

    assert len(created) == 2


def test_failed_pinch_discards_connection_and_retries_once() -> None:
    devices = iter((FakeDevice(failures=1), FakeDevice()))
    adapter = UiautomatorGestureAdapter(
        connector=lambda _serial: next(devices),
        clock=lambda: 0.0,
    )

    adapter.pinch_in("serial")


def test_second_failure_is_wrapped_with_serial_and_no_third_attempt() -> None:
    calls: list[str] = []

    def connect(serial: str) -> FakeDevice:
        calls.append(serial)
        return FakeDevice(failures=1)

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: 0.0)
    with pytest.raises(GestureError, match="serial"):
        adapter.pinch_in("serial")
    assert calls == ["serial", "serial"]
```

- [ ] **Step 2: Run the adapter tests and confirm the missing module failure**

Run: `.venv\Scripts\python.exe -m pytest tests/adb/test_gestures.py -q`

Expected: FAIL during collection because `autococ.adb.gestures` does not exist.

- [ ] **Step 3: Implement the minimal cached adapter**

```python
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

import uiautomator2 as u2  # type: ignore[import-untyped]

MAX_CONNECTION_AGE_S = 1_800.0


class GestureError(RuntimeError):
    """A bounded uiautomator2 gesture could not be completed."""


class GestureDevice(Protocol):
    def pinch_in(self, percent: int, steps: int) -> object: ...


GestureConnector = Callable[[str], GestureDevice]
Clock = Callable[[], float]


@dataclass(slots=True)
class _Connection:
    device: GestureDevice
    connected_at: float


class UiautomatorGestureAdapter:
    def __init__(
        self,
        connector: GestureConnector = u2.connect,
        clock: Clock = monotonic,
    ) -> None:
        self._connector = connector
        self._clock = clock
        self._connections: dict[str, _Connection] = {}

    def pinch_in(self, serial: str, *, percent: int = 80, steps: int = 10) -> None:
        if not serial or not 1 <= percent <= 100 or not 1 <= steps <= 100:
            raise ValueError("Invalid uiautomator2 pinch request")
        for attempt in range(2):
            try:
                connection = self._connection(serial)
                connection.device.pinch_in(percent, steps)
                return
            except Exception as error:
                self._connections.pop(serial, None)
                if attempt == 1:
                    raise GestureError(f"uiautomator2 pinch failed for {serial}") from error

    def _connection(self, serial: str) -> _Connection:
        now = self._clock()
        cached = self._connections.get(serial)
        if cached is not None and now - cached.connected_at < MAX_CONNECTION_AGE_S:
            return cached
        connected = _Connection(self._connector(serial), now)
        self._connections[serial] = connected
        return connected
```

Add `"uiautomator2>=3.5,<4"` to project dependencies and run `uv lock` to update `uv.lock` mechanically.

- [ ] **Step 4: Run focused quality checks**

Run: `.venv\Scripts\python.exe -m pytest tests/adb/test_gestures.py -q`

Expected: all gesture tests PASS.

Run: `.venv\Scripts\python.exe -m ruff check src/autococ/adb/gestures.py tests/adb/test_gestures.py`

Expected: exit 0.

- [ ] **Step 5: Commit Task 1**

```powershell
git add pyproject.toml uv.lock src/autococ/adb/gestures.py tests/adb/test_gestures.py
git commit -m "feat: add cached u2 pinch adapter"
```

### Task 2: Authorize pinch gestures through DeviceSession

**Files:**
- Modify: `src/autococ/adb/session.py`
- Modify: `src/autococ/emulators/mumu.py`
- Modify: `tests/adb/test_session.py`
- Modify: `tests/emulators/test_mumu.py`

**Interfaces:**
- Consumes: `UiautomatorGestureAdapter.pinch_in(serial, percent=80, steps=10)`.
- Produces: `DeviceSession.pinch_in(token, *, percent: int = 80, steps: int = 10) -> None` and a shared gesture adapter owned by each `MuMuAdapter`.

- [ ] **Step 1: Write failing DeviceSession and MuMu wiring tests**

```python
class FakeGestures:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def pinch_in(self, serial: str, *, percent: int = 80, steps: int = 10) -> None:
        self.calls.append((serial, percent, steps))


def test_pinch_uses_the_input_dispatch_lease_and_selected_serial() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)

    session.pinch_in(RecordingToken([]))

    assert gestures.calls == [("127.0.0.1:7555", 80, 10)]


def test_pre_cancelled_token_prevents_pinch() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)
    with pytest.raises(CancelledError):
        session.pinch_in(RecordingToken([], cancelled=True))
    assert gestures.calls == []


def test_revoked_session_prevents_pinch() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)
    session.revoke_input()
    with pytest.raises(RuntimeError, match="revoked"):
        session.pinch_in(RecordingToken([]))
    assert gestures.calls == []
```

In the MuMu test, inject one `FakeGestures`, connect two candidates, and assert both returned
sessions reference it by exercising `pinch_in` on each serial.

- [ ] **Step 2: Run focused tests and confirm missing constructor/method failures**

Run: `.venv\Scripts\python.exe -m pytest tests/adb/test_session.py tests/emulators/test_mumu.py -q`

Expected: FAIL because `DeviceSession` has no `gestures` parameter or `pinch_in` method.

- [ ] **Step 3: Add the gesture protocol and lease-bound session method**

```python
class GestureInput(Protocol):
    def pinch_in(self, serial: str, *, percent: int = 80, steps: int = 10) -> None: ...


class DeviceSession:
    def __init__(
        self,
        runner: SessionRunner,
        serial: str,
        *,
        gestures: GestureInput | None = None,
    ) -> None:
        self.runner = runner
        self.serial = serial
        self._gestures = gestures
        # retain existing fields

    def pinch_in(
        self,
        token: CancellationCheckpoint,
        *,
        percent: int = 80,
        steps: int = 10,
    ) -> None:
        if self._gestures is None:
            raise RuntimeError("uiautomator2 gestures are unavailable")
        self._dispatch_input(
            token,
            lambda: self._gestures.pinch_in(
                self.serial,
                percent=percent,
                steps=steps,
            ),
        )
```

Construct one `UiautomatorGestureAdapter` in `MuMuAdapter.__init__`, allow test injection, and
pass that same instance to every `DeviceSession` returned by `connect`.

- [ ] **Step 4: Run focused checks**

Run: `.venv\Scripts\python.exe -m pytest tests/adb/test_session.py tests/emulators/test_mumu.py -q`

Expected: all focused tests PASS.

Run: `.venv\Scripts\python.exe -m mypy src/autococ/adb src/autococ/emulators/mumu.py`

Expected: exit 0.

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/autococ/adb/session.py src/autococ/emulators/mumu.py tests/adb/test_session.py tests/emulators/test_mumu.py
git commit -m "feat: authorize u2 gestures per MuMu session"
```

### Task 3: Deterministic order, outward coordinates, and paced deployment

**Files:**
- Modify: `src/autococ/deployment/catalog.py`
- Modify: `src/autococ/deployment/executor.py`
- Modify: `tests/deployment/test_catalog.py`
- Modify: `tests/deployment/test_executor.py`

**Interfaces:**
- Consumes: validated built-in coordinate profiles and `CancellationToken.wait(seconds)`.
- Produces: built-in actions ordered by category, 24-pixel directional boundary offsets, and `DeploymentExecutor.execute(..., action_observer: Callable[[str], None] | None = None)`.

- [ ] **Step 1: Write failing catalog order and coordinate tests**

```python
def test_builtin_order_is_troops_siege_heroes_spells() -> None:
    program = catalog.load_builtin("electro_dragon", Direction.TOP_LEFT)
    assert [action.type for action in program.actions] == [
        "drop_troop",
        "drop_troop",
        "drop_siege",
        "drop_hero",
        "drop_spell",
        "drop_spell",
    ]


def test_top_left_offsets_only_boundary_deployment_points() -> None:
    raw = json.loads((ASSET_ROOT / "defaults" / "coords.json").read_text())
    source = raw["CUSTOM_COORDS"]["electro_dragon"]["top_left"]
    program = catalog.load_builtin("electro_dragon", Direction.TOP_LEFT)
    assert program.coordinate_sets["@troops"][0] == (
        source["troops"][0][0] - 24,
        source["troops"][0][1] - 24,
    )
    assert program.coordinate_sets["@heroes"][0] == (
        source["heroes"][0][0] - 24,
        source["heroes"][0][1] - 24,
    )
    assert program.coordinate_sets["@rage"] == tuple(map(tuple, source["rage"]))
    assert program.coordinate_sets["@freeze"] == tuple(map(tuple, source["freeze"]))
```

Parameterize the offset assertion for all four directions and assert components are clamped
to `0..1599` and `0..899`. Add a custom program assertion proving `@custom` is unchanged.

- [ ] **Step 2: Write failing executor pacing and category tests**

```python
def test_executor_waits_120_ms_between_consecutive_deployment_inputs() -> None:
    token = FakeToken()
    DeploymentExecutor(session, assets).execute(program, frame, token)
    assert token.waits == [0.12] * (len(session.taps) - 1)


def test_executor_reports_each_category_once_in_execution_order() -> None:
    categories: list[str] = []
    DeploymentExecutor(session, assets).execute(
        program,
        frame,
        FakeToken(),
        action_observer=categories.append,
    )
    assert categories == ["troops", "siege", "heroes", "spells"]
```

- [ ] **Step 3: Run focused tests and confirm order, offset and pacing failures**

Run: `.venv\Scripts\python.exe -m pytest tests/deployment/test_catalog.py tests/deployment/test_executor.py -q`

Expected: FAIL because siege precedes neither heroes nor explicit pacing, and coordinates are unshifted.

- [ ] **Step 4: Implement explicit role assembly and directional boundary transforms**

```python
_BOUNDARY_ROLES = frozenset({"troops", "balloons", "heroes"})
_OUTWARD_OFFSETS = {
    Direction.TOP_LEFT: (-24, -24),
    Direction.TOP_RIGHT: (24, -24),
    Direction.BOTTOM_LEFT: (-24, 24),
    Direction.BOTTOM_RIGHT: (24, 24),
}


def _offset_builtin_points(
    role: str,
    points: list[list[int]],
    direction: Direction,
) -> list[list[int]]:
    if role not in _BOUNDARY_ROLES:
        return points
    dx, dy = _OUTWARD_OFFSETS[direction]
    return [
        [
            min(max(x + dx, 0), REFERENCE_WIDTH - 1),
            min(max(y + dy, 0), REFERENCE_HEIGHT - 1),
        ]
        for x, y in points
    ]
```

Build actions in four explicit loops: available troop roles from `("balloons", "troops")`,
then one all-siege action, one all-heroes action, then available spell roles from
`("rage", "freeze")`. Do not derive execution order from JSON dictionary order.

- [ ] **Step 5: Implement one paced tap path and category observer**

```python
_DEPLOYMENT_INPUT_INTERVAL_S = 0.12


def _action_category(action: DeploymentAction) -> str | None:
    if isinstance(action, DropTroopAction):
        return "troops"
    if isinstance(action, DropSiegeAction):
        return "siege"
    if isinstance(action, DropHeroAction | UseAbilityAction):
        return "heroes"
    if isinstance(action, DropSpellAction):
        return "spells"
    return None
```

Inside `execute`, route every icon and map tap through a local `paced_tap` closure. It calls
`token.wait(0.12)` before every tap except the first, then calls `self._session.tap`. Notify
the observer once when the category changes; `DelayAction` does not create a category.

- [ ] **Step 6: Run focused checks**

Run: `.venv\Scripts\python.exe -m pytest tests/deployment/test_catalog.py tests/deployment/test_executor.py -q`

Expected: all focused tests PASS.

Run: `.venv\Scripts\python.exe -m ruff check src/autococ/deployment tests/deployment`

Expected: exit 0.

- [ ] **Step 7: Commit Task 3**

```powershell
git add src/autococ/deployment/catalog.py src/autococ/deployment/executor.py tests/deployment/test_catalog.py tests/deployment/test_executor.py
git commit -m "fix: zoom-align main village deployment"
```

### Task 4: Zoom, recapture, scene revalidation, and Vietnamese activity logs

**Files:**
- Modify: `src/autococ/main_village/port.py`
- Modify: `src/autococ/__main__.py`
- Modify: `src/autococ/activity_log.py`
- Modify: `tests/main_village/test_port.py`
- Modify: `tests/test_runtime.py`
- Modify: `tests/test_activity_log.py`

**Interfaces:**
- Consumes: `DeviceSession.pinch_in`, `DeploymentExecutor.execute(..., action_observer=...)`, `EventBus`.
- Produces: a post-zoom-only deployment flow and phases `zoom_started`, `zoom_completed`, and `deployment_category`.

- [ ] **Step 1: Write failing port tests for zoom ordering and post-zoom safety**

Extend `FakeSession` with `pinches` and an `operations` list. Extend `FakeExecutor` to record
the observer and append `execute` to operations.

```python
def test_deploy_zooms_twice_settles_recaptures_then_executes() -> None:
    before = frame(5)
    after = frame(6)
    port, session, _, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    token = FakeToken()

    port.deploy(token)

    assert session.pinches == [(80, 10), (80, 10)]
    assert token.waits[:2] == [0.35, 1.0]
    assert session.operations == ["capture", "pinch", "pinch", "capture", "execute"]
    assert executor.calls == [(program(), (160, 90))]


def test_untrusted_post_zoom_scene_fails_before_executor_or_map_taps() -> None:
    before = frame(7)
    after = frame(8)
    port, session, _, executor, _events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.HOME)),
        ]
    )
    with pytest.raises(SafetyStop, match="post-zoom"):
        port.deploy(FakeToken())
    assert executor.calls == []
    assert session.taps == []
```

Add cancellation tests after the first 350 ms wait and before the post-zoom capture.

- [ ] **Step 2: Write failing activity log tests**

```python
assert "Đang thu nhỏ bản đồ" in format_activity_event(
    event("Main Village zoom_started", serial="127.0.0.1:16384"),
    local_timezone=timezone.utc,
)
assert "Đã thu nhỏ bản đồ" in format_activity_event(
    event("Main Village zoom_completed", serial="127.0.0.1:16384"),
    local_timezone=timezone.utc,
)
assert "Đang thả khí tài" in format_activity_event(
    event("Main Village deployment_category", category="siege"),
    local_timezone=timezone.utc,
)
```

- [ ] **Step 3: Run focused tests and confirm zoom/log failures**

Run: `.venv\Scripts\python.exe -m pytest tests/main_village/test_port.py tests/test_runtime.py tests/test_activity_log.py -q`

Expected: FAIL because the port does not pinch or recapture and the new phases are unknown.

- [ ] **Step 4: Implement zoom-before-deploy with post-zoom frame ownership**

Add `pinch_in` to the port's `DeviceInput` protocol. Inject `EventBus` into
`MainVillageDevicePort`. In `deploy`, keep the initial trusted-scene check, publish
`zoom_started`, perform exactly:

```python
self._session.pinch_in(token, percent=80, steps=10)
token.wait(0.35)
self._session.pinch_in(token, percent=80, steps=10)
token.wait(1.0)
```

Then capture a new PNG, re-observe it, require a trusted opponent or battle scene, publish
`zoom_completed`, decode only that PNG, and execute with:

```python
self._executor.execute(
    program,
    frame,
    token,
    action_observer=lambda category: self._publish(
        "deployment_category",
        category=category,
    ),
)
```

Include `serial=self._session.serial` in zoom events. Update the runtime factory to pass its
existing `EventBus` to the port.

- [ ] **Step 5: Add Vietnamese phase formatting**

Map `zoom_started`, `zoom_completed`, and the category values `troops`, `siege`, `heroes`,
and `spells` to concise Vietnamese activity text. Preserve the existing resource and ADB
redaction behavior.

- [ ] **Step 6: Run focused and repository-wide verification**

Run: `.venv\Scripts\python.exe -m pytest tests/main_village/test_port.py tests/test_runtime.py tests/test_activity_log.py -q`

Expected: all focused tests PASS.

Run: `.venv\Scripts\python.exe -m pytest -q`

Expected: full suite PASS with coverage at least 85 percent; the existing Windows symlink skip is allowed.

Run: `.venv\Scripts\python.exe -m ruff check .`

Expected: exit 0.

Run: `.venv\Scripts\python.exe -m mypy src/autococ`

Expected: exit 0.

- [ ] **Step 7: Commit Task 4**

```powershell
git add src/autococ/main_village/port.py src/autococ/__main__.py src/autococ/activity_log.py tests/main_village/test_port.py tests/test_runtime.py tests/test_activity_log.py
git commit -m "feat: zoom before main village deployment"
```

### Task 5: Operator handoff and final packaged-runtime check

**Files:**
- Modify: `docs/main-village-operator-checklist.md`

**Interfaces:**
- Consumes: completed zoom and deployment behavior.
- Produces: exact live verification instructions and log expectations for the user's MuMu instance.

- [ ] **Step 1: Add the live verification checklist**

Document these exact checks:

```markdown
1. Select the verified MuMu endpoint and connect.
2. Open Clash of Clans at the Main Village home screen.
3. Start one Main Village battle with direct control enabled.
4. Confirm the log order: zoom started, zoom completed, troops, siege, heroes, spells.
5. Confirm the camera is fully zoomed out before the first troop leaves the battle bar.
6. Confirm troops, siege and available heroes leave the bar; spell targets remain inside the base.
7. Press Stop during a later run and confirm no new pinch or tap is sent.
```

- [ ] **Step 2: Run final clean verification**

Run: `git diff --check`

Expected: no output.

Run: `.venv\Scripts\python.exe -m pytest -q`

Expected: full suite PASS with coverage at least 85 percent.

Run: `.venv\Scripts\python.exe -m ruff check .`

Expected: exit 0.

Run: `.venv\Scripts\python.exe -m mypy src/autococ`

Expected: exit 0.

- [ ] **Step 3: Commit Task 5**

```powershell
git add docs/main-village-operator-checklist.md
git commit -m "docs: add u2 zoom live checks"
```
