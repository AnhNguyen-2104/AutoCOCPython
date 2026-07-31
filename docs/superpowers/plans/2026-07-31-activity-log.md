# Bot Activity Log Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Display every bot activity event in a bounded dashboard log, persist
the same full text to seven days of UTF-8 daily files, and explain why an
accepted Main Village opponent did not reach deployment.

**Architecture:** Reuse `BotEvent` as the only activity stream. A new
`ActivityJournal` formats and persists drained events without affecting bot
state; `AutoCOCApp` renders the returned lines; Main Village enriches existing
events and preserves safe executor causes.

**Tech Stack:** Python 3.12 standard library, CustomTkinter, Pydantic, pytest,
Ruff, mypy.

## Global Constraints

- Do not send ADB input or interact with live MuMu during implementation, tests, or review.
- `BotEvent` remains the single ordered source of UI and file activity.
- The existing `Bot:` header selection, ERROR precedence, 40-character truncation, control state, and 25-event drain limit must remain unchanged.
- UI history is read-only, auto-scrolls, and retains exactly the newest 500 lines across mode-page rerenders.
- Daily files are `logs/autococ-YYYY-MM-DD.log`, UTF-8, append-only, and retain the current local date plus six previous calendar dates.
- Cleanup may inspect only regular non-symlink files matching `autococ-YYYY-MM-DD.log`; unrelated files and symlinks are never removed.
- File-system logging errors are non-fatal and repeated identical errors are shown only once until a write succeeds.
- File and panel messages are not truncated and contain no screenshots, credentials, raw ADB output, or gem data.
- Preserve scene thresholds, resource acceptance policy, deployment coordinates, cancellation, Builder Base, walls, Clan Games, and ADB authorization.
- Do not add external dependencies.

---

### Task 1: Add the human-readable daily activity journal

**Files:**
- Create: `src/autococ/activity_log.py`
- Create: `tests/test_activity_log.py`

**Interfaces:**
- Produces: `MAX_ACTIVITY_LINES = 500`.
- Produces: `format_activity_event(event: BotEvent, *, local_timezone: tzinfo) -> str`.
- Produces: `ActivityJournal(base_dir: Path, *, retain_days: int = 7, local_timezone: tzinfo | None = None)`.
- Produces: `ActivityJournal.log_dir: Path`.
- Produces: `ActivityJournal.record(events: Iterable[BotEvent]) -> tuple[str, ...]`.

- [ ] **Step 1: Write failing formatter tests**

Create tests with explicit UTC/local timezone values. Cover:

```python
def test_formats_known_main_village_resource_and_deployment_events_in_vietnamese() -> None:
    accepted = BotEvent(
        state=BotState.RUNNING,
        message="Main Village opponent_accepted",
        details={
            "gold": 1_573_444,
            "elixir": 1_245_197,
            "dark_elixir": 20_329,
            "min_gold": 500_000,
            "min_elixir": 500_000,
            "min_dark_elixir": 100,
            "min_gold_elixir_sum": 1_000_000,
            "resource_confidence": 0.96,
        },
        created_at=datetime(2026, 7, 31, 5, 41, 2, tzinfo=UTC),
    )
    line = format_activity_event(
        accepted,
        local_timezone=timezone(timedelta(hours=7)),
    )
    assert line.startswith("[12:41:02] INFO")
    assert "Đối thủ đạt ngưỡng" in line
    assert "1.573.444/500.000" in line
    assert "20.329/100" in line
```

Also assert:

- `opponent_skipped` contains the skip count, readable/unreadable resources,
  configured minimums, and does not mutate `event.details`;
- `deployment_started` contains combo and direction;
- ERROR messages are untruncated, have newlines collapsed to spaces, and map
  the known missing/low-confidence deployment icon prefix to readable
  Vietnamese;
- unknown future messages remain visible with stable sorted detail fields.

- [ ] **Step 2: Write failing daily-file and retention tests**

Using `tmp_path`, assert:

- two events on one local date append in order to
  `logs/autococ-2026-07-31.log`;
- Vietnamese is preserved when read with UTF-8;
- events spanning two injected local dates write to two files;
- eight matching dated files leave only the newest seven dates after record;
- unrelated files, malformed matching names, directories, and symlinks remain;
- constructing with `retain_days=0` raises `ValueError`;
- when `logs` is a regular file, `record()` returns all event display lines
  plus one warning; a second identical failure returns event lines without a
  duplicate warning; a later successful write clears suppression.

- [ ] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_activity_log.py -q
```

Expected: collection fails because `autococ.activity_log` does not exist.

- [ ] **Step 4: Implement the minimal formatter**

Use an explicit phase map for controller/Main Village messages and small
formatters for resource and deployment details. Use:

```python
def format_activity_event(
    event: BotEvent,
    *,
    local_timezone: tzinfo,
) -> str:
    local_time = event.created_at.astimezone(local_timezone)
    level = "ERROR" if event.state is BotState.ERROR else "INFO"
    body = _format_event_body(event).replace("\r", " ").replace("\n", " ")
    return f"[{local_time:%H:%M:%S}] {level:<5} {body}"
```

Use dot-separated Vietnamese integer formatting without locale-global state.
Do not mutate the event or its details.

- [ ] **Step 5: Implement non-fatal daily append and safe retention**

`ActivityJournal.record()` must:

1. materialize events once and format all lines;
2. group lines by the event's injected local date;
3. create `base_dir / "logs"` and append each date group as UTF-8;
4. remove only regular, non-symlink, strictly parsed matching files older than
   `datetime.now(local_timezone).date() - timedelta(days=6)`, so retention is
   anchored to the current local calendar date even when delayed events are
   recorded;
5. catch `OSError`, append one visible warning for a new error string, and
   never re-raise;
6. reset the error fingerprint after a successful write/cleanup.

- [ ] **Step 6: Run GREEN and task verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_activity_log.py -q
.\.venv\Scripts\python.exe -m ruff check src\autococ\activity_log.py tests\test_activity_log.py
.\.venv\Scripts\python.exe -m mypy --strict src
git diff --check
```

- [ ] **Step 7: Commit**

Commit:

```text
feat: add persistent bot activity journal
```

---

### Task 2: Show the bounded activity log in the dashboard

**Files:**
- Modify: `src/autococ/__main__.py`
- Modify: `src/autococ/ui/app.py`
- Modify: `tests/test_diagnostics.py`
- Modify: `tests/ui/test_view_model.py`
- Modify: `tests/ui/test_runtime_controls.py`

**Interfaces:**
- Consumes: `ActivityJournal`, `MAX_ACTIVITY_LINES`, and `ActivityJournal.record(...)` from Task 1.
- Changes: `AutoCOCApp.__init__(..., activity_journal: ActivityJournal)`.
- Produces: `AutoCOCApp._append_activity_lines(lines: Iterable[str]) -> None`.
- Produces: `AutoCOCApp._clear_activity_display() -> None`.
- Produces: `AutoCOCApp._open_log_directory() -> None`.

- [ ] **Step 1: Write failing event-drain UI tests**

Update the headless app fixtures with a fake journal whose `record()` stores
the complete event batch and returns deterministic lines.

Add tests proving:

- all events from a 25-item drained batch reach the journal and display in
  original order even though only one drives the header;
- ERROR header precedence and runtime controls remain unchanged;
- `_activity_lines` retains only the newest 500 lines;
- a mode-page rerender restores the existing deque contents;
- `_clear_activity_display()` clears only the deque/text box and does not call
  the journal or delete a file;
- a journal write warning returned by `record()` is displayed without changing
  `_bot_state`.

- [ ] **Step 2: Write failing monitor and log-folder tests**

Extend the existing no-Tk dashboard widget test to assert the monitor builds:

- heading `Nhật ký hoạt động`;
- one read-only `CTkTextbox`;
- `Xóa hiển thị`;
- `Mở thư mục log`.

Patch `os.startfile` and assert `_open_log_directory()` creates/opens exactly
`activity_journal.log_dir`. Assert an `OSError` is reported with a message box
and does not change bot state.

- [ ] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\test_diagnostics.py `
  tests\ui\test_view_model.py `
  tests\ui\test_runtime_controls.py `
  -q
```

Expected: failures for the new constructor dependency, missing text box, and
missing activity methods.

- [ ] **Step 4: Compose the journal at application startup**

In `main()`:

```python
activity_journal = ActivityJournal(base_dir)
AutoCOCApp(
    view_model,
    BotController(events),
    events,
    lambda session, config, bus: build_runtime(base_dir, session, config, bus),
    activity_journal,
).mainloop()
```

Keep the journal tied to `application_base_dir()` so source runs write to
`D:\COC\AutoCOCPython\logs`.

- [ ] **Step 5: Add persistent UI history and monitor widgets**

Initialize:

```python
self.activity_journal = activity_journal
self._activity_lines: deque[str] = deque(maxlen=MAX_ACTIVITY_LINES)
```

Below the preview/capture controls, create a read-only `CTkTextbox` and the two
buttons. `_append_activity_lines()` extends the bounded deque, rerenders the
full current contents only when new lines arrive, and scrolls to `"end"`.
`_render_mode_page()` must repopulate the new text box from the persistent
deque.

- [ ] **Step 6: Journal every drained event without changing header behavior**

Immediately after:

```python
events = self.event_bus.drain(limit=MAX_EVENTS_PER_TICK)
```

record and render the whole batch:

```python
if events:
    AutoCOCApp._append_activity_lines(
        self,
        self.activity_journal.record(events),
    )
```

Then retain the existing latest/error event selection and control updates
unchanged.

- [ ] **Step 7: Run GREEN and task verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\test_diagnostics.py `
  tests\ui\test_view_model.py `
  tests\ui\test_runtime_controls.py `
  tests\test_activity_log.py `
  -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy --strict src
git diff --check
```

- [ ] **Step 8: Commit**

Commit:

```text
feat: show bot activity log in dashboard
```

---

### Task 3: Explain opponent decisions and deployment failures

**Files:**
- Modify: `src/autococ/main_village/engine.py`
- Modify: `src/autococ/main_village/port.py`
- Modify: `tests/main_village/test_engine.py`
- Modify: `tests/main_village/test_port.py`
- Modify: `tests/test_controller.py`
- Modify: `tests/test_activity_log.py`

**Interfaces:**
- Enriches: `Main Village opponent_accepted`.
- Enriches: `Main Village opponent_skipped`.
- Enriches: `Main Village deployment_started`.
- Preserves: existing phase names and order.
- Changes terminal deployment error to include its safe underlying cause.

- [ ] **Step 1: Write failing structured-detail engine tests**

For accepted and skipped opponents, assert exact details:

```python
{
    "gold": resources.gold,
    "elixir": resources.elixir,
    "dark_elixir": resources.dark_elixir,
    "resource_confidence": resources.confidence,
    "min_gold": settings.min_gold,
    "min_elixir": settings.min_elixir,
    "min_dark_elixir": settings.min_dark_elixir,
    "min_gold_elixir_sum": settings.min_gold_elixir_sum,
}
```

`opponent_skipped` additionally includes `"skips"`. Unreadable resources use
`None` values and their actual confidence.

Assert `deployment_started` contains:

```python
{
    "combo": settings.combo_name,
    "direction": settings.deployment_direction.value,
}
```

Keep all existing phase-order assertions.

- [ ] **Step 2: Write failing cause-propagation tests**

Make a fake deployment executor raise:

```python
DeploymentSafetyError(
    "Missing or low-confidence deployment icon: dragon.png"
)
```

Assert `MainVillageDevicePort.deploy()` raises:

```text
Validated deployment could not be executed: Missing or low-confidence deployment icon: dragon.png
```

with zero device input. Add a controller test proving the complete string
reaches a terminal ERROR `BotEvent` without header-style truncation.

- [ ] **Step 3: Run RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\main_village\test_engine.py `
  tests\main_village\test_port.py `
  tests\test_controller.py `
  tests\test_activity_log.py `
  -q
```

Expected: detail assertions and specific cause propagation fail.

- [ ] **Step 4: Add one resource-detail helper and enrich existing phases**

Add a private engine helper returning the exact resource/settings dictionary.
Widen `_publish()` to accept `**details: object`.

Compute the details before policy evaluation, then publish them on the existing
accepted/skipped phases. Publish combo and direction on
`deployment_started`. Do not add or reorder phases.

- [ ] **Step 5: Preserve the safe deployment cause**

In the existing executor exception wrapper:

```python
detail = str(error).strip() or type(error).__name__
raise SafetyStop(
    f"Validated deployment could not be executed: {detail}"
) from error
```

Cancellation remains separately re-raised. Do not include traceback text,
screenshots, or ADB output.

- [ ] **Step 6: Run GREEN and focused integration verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\main_village `
  tests\integration\test_main_village_offline.py `
  tests\test_controller.py `
  tests\test_activity_log.py `
  -q
```

- [ ] **Step 7: Run full verification**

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

- [ ] **Step 8: Commit**

Commit:

```text
feat: explain main village deployment decisions
```
