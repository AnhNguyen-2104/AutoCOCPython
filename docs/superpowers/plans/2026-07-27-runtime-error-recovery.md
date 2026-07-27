# Runtime Asset and Error Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Main Village start with the repository's compatible digit templates and let the operator recover with the Stop button after a worker error without the error text hiding header controls.

**Architecture:** Correct the composition root so `ResourceDigitReader` receives the calibrated RGBA resource digits. Preserve `ERROR` as a visible terminal state, but make Stop clear that state through `BotController`, and bound the message rendered in the fixed-width header.

**Tech Stack:** Python 3.12, CustomTkinter, OpenCV, pytest, Ruff, mypy.

## Global Constraints

- Do not send ADB input or interact with live MuMu while implementing or testing.
- Main Village resource OCR must use `assets/templates/digits`, not `assets/templates/scid_chars`.
- A worker exception must still publish its original `BotState.ERROR` event and message.
- In `BotState.ERROR`, Start and Pause remain disabled, Stop is enabled, and pressing Stop transitions the controller to `BotState.IDLE`.
- Header event messages longer than `40` characters must be rendered as the first `39` characters followed by `…`; the full exception remains unchanged in the event object.
- Do not change Builder Base, wall-upgrade, Clan Games, ADB session authorization, or deployment behavior.

---

### Task 1: Repair Main Village startup and recoverable error controls

**Files:**
- Modify: `src/autococ/__main__.py`
- Modify: `src/autococ/controller.py`
- Modify: `src/autococ/ui/app.py`
- Test: `tests/test_runtime.py`
- Test: `tests/test_controller.py`
- Test: `tests/ui/test_runtime_controls.py`
- Test: `tests/ui/test_view_model.py`

**Interfaces:**
- Consumes: `ResourceDigitReader(Path)`, `BotController.stop() -> bool`, `BotEvent.message`.
- Produces: `AutoCOCApp._format_event_message(message: str) -> str`.

- [ ] **Step 1: Write failing resource-path regression tests**

Change the existing factory assertion to:

```python
assert calls["digits"] == base_dir / "assets" / "templates" / "digits"
```

Add `DeviceSession` and `MainVillageEngine` imports, then add a repository-asset regression that constructs the real factory:

```python
def test_repository_main_village_factory_accepts_its_digit_assets() -> None:
    project_root = Path(__file__).parents[1]
    session = cast(DeviceSession, object())

    engine = entry_point.build_main_village_factory(project_root)(
        session,
        AppConfig().main_village,
        EventBus(),
    )

    assert isinstance(engine, MainVillageEngine)
```

- [ ] **Step 2: Verify the resource tests fail for the reported reason**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_runtime.py -q
```

Expected: FAIL because the composition root still passes `scid_chars` and the real factory raises `Unreadable digit template`.

- [ ] **Step 3: Write failing controller and UI recovery tests**

Add a controller test that runs a failing worker, calls `stop()` after the thread has cleared, and expects:

```python
assert controller.stop() is True
assert controller.state is BotState.IDLE
assert [event.state for event in events.drain()] == [
    BotState.RUNNING,
    BotState.ERROR,
    BotState.IDLE,
]
```

Add UI assertions for `BotState.ERROR`:

```python
assert app.start_button.values[-1] == {"state": "disabled"}
assert app.pause_button.values[-1] == {
    "text": "Tạm dừng",
    "state": "disabled",
}
assert app.stop_button.values[-1] == {"state": "normal"}
```

Add formatting assertions:

```python
assert AutoCOCApp._format_event_message("short") == "short"
message = "x" * 41
assert AutoCOCApp._format_event_message(message) == ("x" * 39) + "…"
```

Verify `_refresh_status()` renders the formatted message but does not mutate the `BotEvent`:

```python
event = BotEvent(state=BotState.ERROR, message="x" * 41)
app.event_bus.publish(event)
AutoCOCApp._refresh_status(app)

assert app.event_label.values[-1] == {"text": f"Bot: {('x' * 39)}…"}
assert event.message == "x" * 41
```

- [ ] **Step 4: Verify the recovery tests fail for the reported reason**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_controller.py tests\ui\test_runtime_controls.py tests\ui\test_view_model.py -q
```

Expected: FAIL because Stop is disabled in `ERROR`, `BotController.stop()` cannot clear a terminal error, and event text is unbounded.

- [ ] **Step 5: Implement the minimal resource fix**

In `build_main_village_factory`, compose:

```python
resource_reader=ResourceDigitReader(template_root / "digits")
```

- [ ] **Step 6: Implement minimal error reset behavior**

In `BotController.stop()`, when no worker thread exists and the state is `BotState.ERROR`, publish `BotState.IDLE` with message `"Stopped"` and return `True`. Preserve the current idle and active-worker behavior.

In `_sync_runtime_controls()`, enable Stop when the state is `RUNNING`, `PAUSED`, or `ERROR`, unless a stop request is already pending. Keep Start and Pause disabled in `ERROR`.

- [ ] **Step 7: Bound only the displayed event text**

Add:

```python
MAX_EVENT_MESSAGE_CHARS = 40

@staticmethod
def _format_event_message(message: str) -> str:
    if len(message) <= MAX_EVENT_MESSAGE_CHARS:
        return message
    return f"{message[: MAX_EVENT_MESSAGE_CHARS - 1]}…"
```

Use the helper only when configuring `event_label`. Do not rewrite or truncate `BotEvent.message`.

- [ ] **Step 8: Run focused and full verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_runtime.py tests\test_controller.py tests\ui\test_runtime_controls.py tests\ui\test_view_model.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy --strict src
uv lock --check
git diff --check
```

Expected: all commands exit `0`; the only allowed skip is the existing Windows symlink-permission test.

- [ ] **Step 9: Commit**

```powershell
git add src/autococ/__main__.py src/autococ/controller.py src/autococ/ui/app.py tests/test_runtime.py tests/test_controller.py tests/ui/test_runtime_controls.py tests/ui/test_view_model.py docs/superpowers/plans/2026-07-27-runtime-error-recovery.md
git commit -m "fix: recover from runtime startup errors"
```
