# AutoCOC Python Foundation and MuMu Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable Python 3.12 desktop foundation that discovers one MuMuPlayer device, connects through ADB, captures a live screenshot, persists the approved configuration, imports approved reference assets, and presents the approved Vietnamese dashboard without performing game automation.

**Architecture:** A CustomTkinter GUI talks to a thread-safe `BotController`; device operations go through `DeviceSession` and `MuMuAdapter`, never directly from widgets. Configuration, events, coordinates, vision primitives, and imported assets are isolated behind typed interfaces so later Main Village, Builder Base, wall-upgrade, and Clan Games engines can plug in without rewriting the foundation.

**Tech Stack:** Python 3.12, CustomTkinter, Pydantic 2, Pillow, NumPy, OpenCV, psutil, pytest, pytest-cov, Ruff, mypy.

## Global Constraints

- Windows desktop target; Python version is `>=3.12,<3.13`.
- Version 1 controls exactly one MuMuPlayer device at a time.
- No C#, original executables, original `.pyd` modules, original license backend, anti-tampering, or updater.
- The removed Smart village-switching mode must not appear in code or UI.
- ADB discovery must support automatic detection plus manual `host:port` fallback.
- Reference assets must be copied into this repository with SHA-256 provenance; runtime must not read from `D:\COC\AutoCOCVN`.
- Device input is disabled in this foundation plan except the explicit diagnostic screenshot and screen-size queries.
- Configuration writes must be atomic; invalid configuration must be backed up before defaults are restored.
- GUI widgets must only be updated on the Tk main thread.
- Tests must not require a running MuMuPlayer.

## Program Decomposition

The approved version-1 specification is split into independently testable plans:

1. **This plan:** foundation, MuMu/ADB connectivity, asset import, vision primitives, configuration, and dashboard.
2. Main Village matchmaking, resource OCR, deployment combos, and Main Village wall upgrades.
3. Builder Base two-stage attacks and Builder Base wall upgrades.
4. Clan Games task engine, recovery hardening, soak testing, and packaging.

Each later plan consumes the interfaces defined here.

## Locked File Structure

```text
AutoCOCPython/
  pyproject.toml
  README.md
  src/autococ/
    __init__.py
    __main__.py
    domain.py
    events.py
    controller.py
    config/
      __init__.py
      models.py
      store.py
    adb/
      __init__.py
      runner.py
      session.py
    emulators/
      __init__.py
      mumu.py
    vision/
      __init__.py
      geometry.py
      templates.py
    assets/
      __init__.py
      importer.py
    ui/
      __init__.py
      view_model.py
      app.py
  scripts/
    import_reference_assets.py
  tests/
    config/test_store.py
    test_controller.py
    adb/test_runner.py
    adb/test_session.py
    emulators/test_mumu.py
    vision/test_geometry.py
    vision/test_templates.py
    assets/test_importer.py
    ui/test_view_model.py
    test_diagnostics.py
```

---

### Task 1: Python Package and Persistent Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/autococ/__init__.py`
- Create: `src/autococ/domain.py`
- Create: `src/autococ/config/__init__.py`
- Create: `src/autococ/config/models.py`
- Create: `src/autococ/config/store.py`
- Create: `tests/config/test_store.py`

**Interfaces:**
- Produces: `BotMode`, `WallResourceMode`, `WallUpgradePolicy`, `MainVillageSettings`, `BuilderBaseSettings`, `ClanGamesSettings`, `AppConfig`.
- Produces: `ConfigStore(path: Path).load() -> AppConfig` and `ConfigStore.save(config: AppConfig) -> None`.
- Consumes: no earlier application interfaces.

- [ ] **Step 1: Add package metadata and the failing configuration tests**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling>=1.25,<2"]
build-backend = "hatchling.build"

[project]
name = "autococ-python"
version = "0.1.0"
description = "Python automation foundation for MuMuPlayer"
readme = "README.md"
requires-python = ">=3.12,<3.13"
dependencies = [
  "customtkinter>=5.2,<6",
  "numpy>=2.0,<3",
  "opencv-python-headless>=4.10,<5",
  "pillow>=10.4,<12",
  "psutil>=6,<8",
  "pydantic>=2.8,<3",
]

[project.optional-dependencies]
dev = [
  "mypy>=1.11,<2",
  "pytest>=8.3,<9",
  "pytest-cov>=5,<7",
  "ruff>=0.6,<1",
]

[project.scripts]
autococ = "autococ.__main__:main"

[tool.hatch.build.targets.wheel]
packages = ["src/autococ"]

[tool.pytest.ini_options]
addopts = "-ra"
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]

[tool.mypy]
python_version = "3.12"
strict = true
packages = ["autococ"]
```

Create `tests/config/test_store.py`:

```python
import json
from pathlib import Path

from autococ.config.models import AppConfig, BotMode, WallResourceMode
from autococ.config.store import ConfigStore


def test_defaults_match_approved_design() -> None:
    config = AppConfig()

    assert config.selected_mode is BotMode.MAIN_VILLAGE
    assert config.main_village.min_gold == 500_000
    assert config.main_village.min_elixir == 500_000
    assert config.main_village.min_dark_elixir == 100
    assert config.main_village.min_gold_elixir_sum == 1_000_000
    assert config.main_village.wall.resource_mode is WallResourceMode.BOTH
    assert config.main_village.wall.should_trigger(attacks=10, resource_full=False)
    assert config.main_village.wall.should_trigger(attacks=0, resource_full=True)


def test_store_round_trips_atomically(tmp_path: Path) -> None:
    path = tmp_path / "app.json"
    store = ConfigStore(path)
    config = AppConfig()
    config.manual_adb_endpoint = "127.0.0.1:7555"

    store.save(config)

    assert store.load() == config
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_config_is_backed_up_and_replaced(tmp_path: Path) -> None:
    path = tmp_path / "app.json"
    path.write_text("{broken", encoding="utf-8")

    loaded = ConfigStore(path).load()

    assert loaded == AppConfig()
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1
    assert len(list(tmp_path.glob("app.invalid-*.json"))) == 1
```

- [ ] **Step 2: Run the configuration tests and verify the import failure**

Run:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest tests/config/test_store.py -v
```

Expected: collection fails with `ModuleNotFoundError: No module named 'autococ.config'`.

- [ ] **Step 3: Implement the typed configuration models**

Create `src/autococ/__init__.py`:

```python
"""AutoCOC Python."""

__version__ = "0.1.0"
```

Create `src/autococ/domain.py`:

```python
from enum import StrEnum


class BotMode(StrEnum):
    MAIN_VILLAGE = "main_village"
    BUILDER_BASE = "builder_base"
    CLAN_GAMES = "clan_games"


class WallResourceMode(StrEnum):
    GOLD = "gold"
    ELIXIR = "elixir"
    BOTH = "both"
```

Create `src/autococ/config/__init__.py`:

```python
from autococ.config.models import AppConfig
from autococ.config.store import ConfigStore

__all__ = ["AppConfig", "ConfigStore"]
```

Create `src/autococ/config/models.py`:

```python
from pydantic import BaseModel, ConfigDict, Field

from autococ.domain import BotMode, WallResourceMode


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class WallUpgradePolicy(StrictModel):
    enabled: bool = False
    after_attacks_enabled: bool = True
    after_attacks_count: int = Field(default=10, ge=1, le=10_000)
    when_resource_full_enabled: bool = True
    resource_mode: WallResourceMode = WallResourceMode.BOTH

    def should_trigger(self, *, attacks: int, resource_full: bool) -> bool:
        if not self.enabled:
            return False
        attack_trigger = self.after_attacks_enabled and attacks >= self.after_attacks_count
        full_trigger = self.when_resource_full_enabled and resource_full
        return attack_trigger or full_trigger


class MainVillageSettings(StrictModel):
    min_gold: int = Field(default=500_000, ge=0)
    min_elixir: int = Field(default=500_000, ge=0)
    min_dark_elixir: int = Field(default=100, ge=0)
    min_gold_elixir_sum: int = Field(default=1_000_000, ge=0)
    combo_name: str = "electro_dragon"
    custom_combo_path: str | None = None
    wall: WallUpgradePolicy = Field(
        default_factory=lambda: WallUpgradePolicy(enabled=True)
    )


class BuilderBaseSettings(StrictModel):
    two_stage_enabled: bool = True
    combo_name: str = "spread_all"
    wall: WallUpgradePolicy = Field(
        default_factory=lambda: WallUpgradePolicy(enabled=True)
    )


class ClanGamesSettings(StrictModel):
    enabled_groups: set[str] = Field(
        default_factory=lambda: {
            "loot",
            "heroes",
            "specific",
            "troops",
            "walls",
            "spells",
            "machines",
            "shared",
        }
    )
    excluded_tasks: set[str] = Field(default_factory=set)
    allowed_villages: set[BotMode] = Field(
        default_factory=lambda: {BotMode.MAIN_VILLAGE, BotMode.BUILDER_BASE}
    )


class AppConfig(StrictModel):
    schema_version: int = 1
    selected_mode: BotMode = BotMode.MAIN_VILLAGE
    manual_adb_endpoint: str | None = None
    main_village: MainVillageSettings = Field(default_factory=MainVillageSettings)
    builder_base: BuilderBaseSettings = Field(default_factory=BuilderBaseSettings)
    clan_games: ClanGamesSettings = Field(default_factory=ClanGamesSettings)


__all__ = [
    "AppConfig",
    "BotMode",
    "BuilderBaseSettings",
    "ClanGamesSettings",
    "MainVillageSettings",
    "WallResourceMode",
    "WallUpgradePolicy",
]
```

Create `src/autococ/config/store.py`:

```python
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkstemp

from pydantic import ValidationError

from autococ.config.models import AppConfig


class ConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> AppConfig:
        if not self.path.exists():
            config = AppConfig()
            self.save(config)
            return config
        try:
            return AppConfig.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError):
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup = self.path.with_name(f"{self.path.stem}.invalid-{stamp}.json")
            self.path.replace(backup)
            config = AppConfig()
            self.save(config)
            return config

    def save(self, config: AppConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, raw_path = mkstemp(
            prefix=f"{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        temp_path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(config.model_dump_json(indent=2))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        finally:
            temp_path.unlink(missing_ok=True)
```

Create `README.md`:

```markdown
# AutoCOC Python

Python 3.12 desktop automation foundation for MuMuPlayer.

The project is a clean implementation. It does not load the compiled modules,
license system, updater, or executables from the reference distribution.
```

- [ ] **Step 4: Run focused and static checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/config/test_store.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 5: Commit the configuration foundation**

```powershell
git add pyproject.toml README.md src/autococ tests/config
git commit -m "feat: add typed application configuration"
```

---

### Task 2: Events and Thread-Safe Bot Controller

**Files:**
- Create: `src/autococ/events.py`
- Create: `src/autococ/controller.py`
- Create: `tests/test_controller.py`

**Interfaces:**
- Consumes: `BotMode` from Task 1.
- Produces: `BotState`, `BotEvent`, `EventBus.publish()`, `EventBus.drain()`.
- Produces: `CancellationToken`, `BotController.start(mode, worker)`, `pause()`, `resume()`, `stop()`.

- [ ] **Step 1: Write lifecycle tests**

Create `tests/test_controller.py`:

```python
import time

from autococ.controller import BotController, CancellationToken
from autococ.domain import BotMode
from autococ.events import BotState, EventBus


def test_controller_runs_worker_and_returns_to_idle() -> None:
    events = EventBus()
    controller = BotController(events)
    observed: list[BotMode] = []

    def worker(mode: BotMode, token: CancellationToken) -> None:
        token.checkpoint()
        observed.append(mode)

    controller.start(BotMode.MAIN_VILLAGE, worker)
    controller.join(timeout=1)

    assert observed == [BotMode.MAIN_VILLAGE]
    assert controller.state is BotState.IDLE
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.IDLE,
    ]


def test_pause_blocks_until_resume() -> None:
    events = EventBus()
    controller = BotController(events)
    reached: list[str] = []

    def worker(mode: BotMode, token: CancellationToken) -> None:
        reached.append(mode.value)
        token.checkpoint()
        reached.append("resumed")

    controller.pause()
    controller.start(BotMode.BUILDER_BASE, worker)
    time.sleep(0.05)
    assert reached == [BotMode.BUILDER_BASE.value]

    controller.resume()
    controller.join(timeout=1)
    assert reached[-1] == "resumed"
```

- [ ] **Step 2: Verify the missing controller fails**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_controller.py -v
```

Expected: collection fails because `autococ.controller` does not exist.

- [ ] **Step 3: Implement events and controller**

Create `src/autococ/events.py`:

```python
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from queue import Empty, SimpleQueue
from typing import Any


class BotState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class BotEvent:
    state: BotState
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class EventBus:
    def __init__(self) -> None:
        self._queue: SimpleQueue[BotEvent] = SimpleQueue()

    def publish(self, event: BotEvent) -> None:
        self._queue.put(event)

    def drain(self) -> list[BotEvent]:
        events: list[BotEvent] = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except Empty:
                return events
```

Create `src/autococ/controller.py`:

```python
from collections.abc import Callable
from threading import Event, Lock, Thread

from autococ.domain import BotMode
from autococ.events import BotEvent, BotState, EventBus


class CancelledError(RuntimeError):
    pass


class CancellationToken:
    def __init__(self, stopped: Event, resumed: Event) -> None:
        self._stopped = stopped
        self._resumed = resumed

    def checkpoint(self) -> None:
        while not self._resumed.wait(timeout=0.1):
            if self._stopped.is_set():
                raise CancelledError
        if self._stopped.is_set():
            raise CancelledError


Worker = Callable[[BotMode, CancellationToken], None]


class BotController:
    def __init__(self, events: EventBus) -> None:
        self.events = events
        self._state = BotState.IDLE
        self._lock = Lock()
        self._stopped = Event()
        self._resumed = Event()
        self._resumed.set()
        self._thread: Thread | None = None

    @property
    def state(self) -> BotState:
        with self._lock:
            return self._state

    def _set_state(self, state: BotState, message: str) -> None:
        with self._lock:
            self._state = state
        self.events.publish(BotEvent(state=state, message=message))

    def start(self, mode: BotMode, worker: Worker) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Bot worker is already running")
        self._stopped.clear()
        token = CancellationToken(self._stopped, self._resumed)

        def run() -> None:
            self._set_state(BotState.RUNNING, f"Started {mode.value}")
            try:
                worker(mode, token)
            except CancelledError:
                pass
            except Exception as error:
                self._set_state(BotState.ERROR, str(error))
            finally:
                self._set_state(BotState.IDLE, "Stopped")

        self._thread = Thread(target=run, name="autococ-bot", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._resumed.clear()
        if self.state is BotState.RUNNING:
            self._set_state(BotState.PAUSED, "Paused")

    def resume(self) -> None:
        self._resumed.set()
        if self.state is BotState.PAUSED:
            self._set_state(BotState.RUNNING, "Resumed")

    def stop(self) -> None:
        self._set_state(BotState.STOPPING, "Stopping")
        self._stopped.set()
        self._resumed.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
```

- [ ] **Step 4: Run lifecycle tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_controller.py -v
.\.venv\Scripts\python.exe -m ruff check src/autococ/events.py src/autococ/controller.py tests/test_controller.py
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 5: Commit controller lifecycle**

```powershell
git add src/autococ/events.py src/autococ/controller.py tests/test_controller.py
git commit -m "feat: add thread-safe bot controller"
```

---

### Task 3: ADB Runner and Device Session

**Files:**
- Create: `src/autococ/adb/__init__.py`
- Create: `src/autococ/adb/runner.py`
- Create: `src/autococ/adb/session.py`
- Create: `tests/adb/test_runner.py`
- Create: `tests/adb/test_session.py`

**Interfaces:**
- Produces: `CommandResult`, `AdbDevice`, `AdbRunner.list_devices()`, `connect()`, `shell()`, `exec_out()`.
- Produces: `ScreenSize`, `DeviceSession.screen_size()`, `capture_png()`.
- Consumes: no GUI or feature-engine types.

- [ ] **Step 1: Write ADB parsing and session tests**

Create `tests/adb/test_runner.py`:

```python
from pathlib import Path

from autococ.adb.runner import AdbRunner, CommandResult


def test_list_devices_parses_serial_and_state() -> None:
    calls: list[list[str]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        calls.append(args)
        return CommandResult(
            returncode=0,
            stdout="List of devices attached\n127.0.0.1:7555\tdevice product:MuMu\n",
            stderr="",
        )

    runner = AdbRunner(Path("adb.exe"), execute=execute)

    assert [(item.serial, item.state) for item in runner.list_devices()] == [
        ("127.0.0.1:7555", "device")
    ]
    assert calls == [["adb.exe", "devices", "-l"]]
```

Create `tests/adb/test_session.py`:

```python
from autococ.adb.runner import CommandResult
from autococ.adb.session import DeviceSession, ScreenSize


class FakeRunner:
    def shell(self, serial: str, *args: str, timeout: float = 10) -> CommandResult:
        assert serial == "127.0.0.1:7555"
        assert args == ("wm", "size")
        return CommandResult(0, "Physical size: 1600x900\n", "")

    def exec_out(self, serial: str, *args: str, timeout: float = 10) -> bytes:
        assert args == ("screencap", "-p")
        return b"\x89PNG\r\n\x1a\nfixture"


def test_session_reads_size_and_validates_png() -> None:
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555")

    assert session.screen_size() == ScreenSize(width=1600, height=900)
    assert session.capture_png().startswith(b"\x89PNG")
```

- [ ] **Step 2: Run tests and verify missing ADB package**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/adb -v
```

Expected: collection fails because `autococ.adb` does not exist.

- [ ] **Step 3: Implement the ADB runner**

Create `src/autococ/adb/__init__.py`:

```python
from autococ.adb.runner import AdbDevice, AdbRunner
from autococ.adb.session import DeviceSession, ScreenSize

__all__ = ["AdbDevice", "AdbRunner", "DeviceSession", "ScreenSize"]
```

Create `src/autococ/adb/runner.py`:

```python
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class AdbDevice:
    serial: str
    state: str
    details: str


Executor = Callable[[list[str], float], CommandResult]


def _execute(args: list[str], timeout: float) -> CommandResult:
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


class AdbRunner:
    def __init__(self, adb_path: Path, execute: Executor = _execute) -> None:
        self.adb_path = adb_path
        self._execute = execute

    def _run(self, *args: str, timeout: float = 10) -> CommandResult:
        result = self._execute([str(self.adb_path), *args], timeout)
        if result.returncode != 0:
            message = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"ADB command failed: {message}")
        return result

    def list_devices(self) -> list[AdbDevice]:
        result = self._run("devices", "-l")
        devices: list[AdbDevice] = []
        for raw_line in result.stdout.splitlines()[1:]:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=2)
            state = parts[1] if len(parts) > 1 else "unknown"
            details = parts[2] if len(parts) > 2 else ""
            devices.append(AdbDevice(parts[0], state, details))
        return devices

    def connect(self, endpoint: str) -> CommandResult:
        return self._run("connect", endpoint, timeout=15)

    def shell(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> CommandResult:
        return self._run("-s", serial, "shell", *args, timeout=timeout)

    def exec_out(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> bytes:
        completed = subprocess.run(
            [str(self.adb_path), "-s", serial, "exec-out", *args],
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
        return completed.stdout
```

Create `src/autococ/adb/session.py`:

```python
import re
from dataclasses import dataclass
from typing import Protocol

from autococ.adb.runner import CommandResult


class SessionRunner(Protocol):
    def shell(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> CommandResult: ...

    def exec_out(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> bytes: ...


@dataclass(frozen=True, slots=True)
class ScreenSize:
    width: int
    height: int


class DeviceSession:
    def __init__(self, runner: SessionRunner, serial: str) -> None:
        self.runner = runner
        self.serial = serial

    def screen_size(self) -> ScreenSize:
        result = self.runner.shell(self.serial, "wm", "size")
        match = re.search(r"Physical size:\s*(\d+)x(\d+)", result.stdout)
        if match is None:
            raise RuntimeError(f"Unable to parse screen size: {result.stdout!r}")
        return ScreenSize(int(match.group(1)), int(match.group(2)))

    def capture_png(self) -> bytes:
        data = self.runner.exec_out(self.serial, "screencap", "-p")
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ADB screencap did not return PNG data")
        return data
```

- [ ] **Step 4: Run ADB tests and type checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/adb -v
.\.venv\Scripts\python.exe -m ruff check src/autococ/adb tests/adb
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`. If strict mypy rejects test fakes, type only `src` as shown and keep the production interfaces strict.

- [ ] **Step 5: Commit ADB transport**

```powershell
git add src/autococ/adb tests/adb
git commit -m "feat: add ADB runner and device session"
```

---

### Task 4: MuMu Discovery and Manual Endpoint Fallback

**Files:**
- Create: `src/autococ/emulators/__init__.py`
- Create: `src/autococ/emulators/mumu.py`
- Create: `tests/emulators/test_mumu.py`

**Interfaces:**
- Consumes: `AdbRunner`, `AdbDevice`, `DeviceSession`.
- Produces: `DeviceCandidate`, `MuMuAdapter.discover(manual_endpoint)`, `connect(candidate)`.
- Produces: injectable `PortProvider` for Windows process-port discovery.

- [ ] **Step 1: Write discovery tests**

Create `tests/emulators/test_mumu.py`:

```python
from autococ.adb.runner import AdbDevice, CommandResult
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter


class FakeRunner:
    def __init__(self) -> None:
        self.connected: list[str] = []

    def list_devices(self) -> list[AdbDevice]:
        return [AdbDevice("127.0.0.1:7555", "device", "product:MuMu")]

    def connect(self, endpoint: str) -> CommandResult:
        self.connected.append(endpoint)
        return CommandResult(0, f"connected to {endpoint}", "")


def test_discovery_prefers_online_adb_device() -> None:
    adapter = MuMuAdapter(FakeRunner(), port_provider=lambda: [16384])

    assert adapter.discover() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="adb")
    ]


def test_manual_endpoint_is_preserved_and_deduplicated() -> None:
    adapter = MuMuAdapter(FakeRunner(), port_provider=lambda: [7555, 16384])

    candidates = adapter.discover(manual_endpoint="127.0.0.1:16384")

    assert candidates == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="adb"),
        DeviceCandidate("127.0.0.1:16384", connected=False, source="manual"),
    ]
```

- [ ] **Step 2: Verify discovery tests fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/emulators/test_mumu.py -v
```

Expected: collection fails because `autococ.emulators.mumu` does not exist.

- [ ] **Step 3: Implement process-port discovery and adapter**

Create `src/autococ/emulators/__init__.py`:

```python
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter

__all__ = ["DeviceCandidate", "MuMuAdapter"]
```

Create `src/autococ/emulators/mumu.py`:

```python
from collections.abc import Callable
from dataclasses import dataclass

import psutil

from autococ.adb.runner import AdbRunner
from autococ.adb.session import DeviceSession


@dataclass(frozen=True, slots=True)
class DeviceCandidate:
    endpoint: str
    connected: bool
    source: str


PortProvider = Callable[[], list[int]]


def mumu_listening_ports() -> list[int]:
    process_names: dict[int, str] = {}
    for process in psutil.process_iter(["pid", "name"]):
        name = (process.info["name"] or "").lower()
        if "mumu" in name or "nemu" in name:
            process_names[int(process.info["pid"])] = name
    ports = {
        connection.laddr.port
        for connection in psutil.net_connections(kind="tcp")
        if connection.status == psutil.CONN_LISTEN
        and connection.pid in process_names
        and connection.laddr.ip in {"127.0.0.1", "0.0.0.0", "::"}
    }
    return sorted(ports)


class MuMuAdapter:
    def __init__(
        self,
        runner: AdbRunner,
        port_provider: PortProvider = mumu_listening_ports,
    ) -> None:
        self.runner = runner
        self._port_provider = port_provider

    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        candidates: dict[str, DeviceCandidate] = {}
        for device in self.runner.list_devices():
            if device.state == "device":
                candidates[device.serial] = DeviceCandidate(
                    endpoint=device.serial,
                    connected=True,
                    source="adb",
                )
        if manual_endpoint and manual_endpoint not in candidates:
            candidates[manual_endpoint] = DeviceCandidate(
                endpoint=manual_endpoint,
                connected=False,
                source="manual",
            )
        if not candidates:
            for port in self._port_provider():
                endpoint = f"127.0.0.1:{port}"
                candidates[endpoint] = DeviceCandidate(
                    endpoint=endpoint,
                    connected=False,
                    source="process",
                )
        return list(candidates.values())

    def connect(self, candidate: DeviceCandidate) -> DeviceSession:
        if not candidate.connected:
            self.runner.connect(candidate.endpoint)
        return DeviceSession(self.runner, candidate.endpoint)
```

- [ ] **Step 4: Run discovery tests and all checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/emulators/test_mumu.py -v
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 5: Commit MuMu discovery**

```powershell
git add src/autococ/emulators tests/emulators
git commit -m "feat: discover MuMu ADB devices"
```

---

### Task 5: Coordinate Normalization and Template Matching

**Files:**
- Create: `src/autococ/vision/__init__.py`
- Create: `src/autococ/vision/geometry.py`
- Create: `src/autococ/vision/templates.py`
- Create: `tests/vision/test_geometry.py`
- Create: `tests/vision/test_templates.py`

**Interfaces:**
- Produces: `Point`, `Rect`, `ScreenGeometry.to_device()`, `rect_to_device()`.
- Produces: `Detection`, `TemplateMatcher.find_best(scene, template, threshold)`.
- Consumes: NumPy arrays; no device or GUI dependencies.

- [ ] **Step 1: Write geometry and low-confidence tests**

Create `tests/vision/test_geometry.py`:

```python
from autococ.vision.geometry import Point, Rect, ScreenGeometry


def test_coordinates_scale_from_reference_resolution() -> None:
    geometry = ScreenGeometry(reference_width=1600, reference_height=900)

    assert geometry.to_device(Point(800, 450), width=1280, height=720) == Point(640, 360)
    assert geometry.rect_to_device(
        Rect(100, 200, 300, 400),
        width=1280,
        height=720,
    ) == Rect(80, 160, 240, 320)
```

Create `tests/vision/test_templates.py`:

```python
import numpy as np

from autococ.vision.templates import TemplateMatcher


def test_matcher_returns_none_below_threshold() -> None:
    scene = np.zeros((40, 40), dtype=np.uint8)
    template = np.full((5, 5), 255, dtype=np.uint8)

    assert TemplateMatcher().find_best(scene, template, threshold=0.99) is None


def test_matcher_returns_center_and_score() -> None:
    scene = np.zeros((40, 40), dtype=np.uint8)
    template = np.array(
        [[0, 255, 0], [255, 255, 255], [0, 255, 0]],
        dtype=np.uint8,
    )
    scene[10:13, 20:23] = template

    detection = TemplateMatcher().find_best(scene, template, threshold=0.95)

    assert detection is not None
    assert detection.center.x == 21
    assert detection.center.y == 11
    assert detection.score >= 0.95
```

- [ ] **Step 2: Run tests and verify missing vision modules**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/vision -v
```

Expected: collection fails because `autococ.vision` does not exist.

- [ ] **Step 3: Implement geometry and matching**

Create `src/autococ/vision/__init__.py`:

```python
from autococ.vision.geometry import Point, Rect, ScreenGeometry
from autococ.vision.templates import Detection, TemplateMatcher

__all__ = ["Detection", "Point", "Rect", "ScreenGeometry", "TemplateMatcher"]
```

Create `src/autococ/vision/geometry.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int


class ScreenGeometry:
    def __init__(self, reference_width: int, reference_height: int) -> None:
        self.reference_width = reference_width
        self.reference_height = reference_height

    def to_device(self, point: Point, *, width: int, height: int) -> Point:
        return Point(
            round(point.x * width / self.reference_width),
            round(point.y * height / self.reference_height),
        )

    def rect_to_device(self, rect: Rect, *, width: int, height: int) -> Rect:
        top_left = self.to_device(Point(rect.left, rect.top), width=width, height=height)
        bottom_right = self.to_device(
            Point(rect.right, rect.bottom),
            width=width,
            height=height,
        )
        return Rect(top_left.x, top_left.y, bottom_right.x, bottom_right.y)
```

Create `src/autococ/vision/templates.py`:

```python
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.vision.geometry import Point, Rect


@dataclass(frozen=True, slots=True)
class Detection:
    score: float
    center: Point
    bounds: Rect


class TemplateMatcher:
    def find_best(
        self,
        scene: NDArray[np.uint8],
        template: NDArray[np.uint8],
        *,
        threshold: float,
    ) -> Detection | None:
        if scene.ndim != template.ndim:
            raise ValueError("Scene and template must have the same dimensions")
        result = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score < threshold:
            return None
        width = int(template.shape[1])
        height = int(template.shape[0])
        left, top = location
        return Detection(
            score=float(score),
            center=Point(left + width // 2, top + height // 2),
            bounds=Rect(left, top, left + width, top + height),
        )
```

- [ ] **Step 4: Run vision tests and full suite**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/vision -v
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 5: Commit vision primitives**

```powershell
git add src/autococ/vision tests/vision
git commit -m "feat: add coordinate and template vision primitives"
```

---

### Task 6: Approved Reference Asset Import and Hash Manifest

**Files:**
- Create: `src/autococ/assets/__init__.py`
- Create: `src/autococ/assets/importer.py`
- Create: `scripts/import_reference_assets.py`
- Create: `tests/assets/test_importer.py`
- Generated at execution time: `assets/manifest.json`
- Generated at execution time: `assets/templates/`
- Generated at execution time: `assets/models/`
- Generated at execution time: `assets/defaults/`

**Interfaces:**
- Produces: `AssetImporter.import_from(source: Path, destination: Path) -> AssetManifest`.
- Produces: `AssetRecord(relative_path, sha256, size)`.
- Consumes: reference directory supplied explicitly to the script.

- [ ] **Step 1: Write an allow-list import test**

Create `tests/assets/test_importer.py`:

```python
from pathlib import Path

from autococ.assets.importer import AssetImporter


def test_importer_copies_only_approved_assets(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "output"
    (source / "templates" / "models").mkdir(parents=True)
    (source / "templates" / "attack.png").write_bytes(b"png")
    (source / "templates" / "models" / "smart_farm.onnx").write_bytes(b"onnx")
    defaults = source / "bin" / "bin" / "user_configs" / "default"
    defaults.mkdir(parents=True)
    (defaults / "config.json").write_text("{}", encoding="utf-8")
    (source / "bin" / "core_engine.pyd").write_bytes(b"forbidden")
    (source / "manager.exe").write_bytes(b"forbidden")

    manifest = AssetImporter().import_from(source, destination)

    copied = {record.relative_path for record in manifest.files}
    assert "templates/attack.png" in copied
    assert "models/smart_farm.onnx" in copied
    assert "defaults/config.json" in copied
    assert not (destination / "bin" / "core_engine.pyd").exists()
    assert not (destination / "manager.exe").exists()
```

- [ ] **Step 2: Run the importer test and verify failure**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/assets/test_importer.py -v
```

Expected: collection fails because `autococ.assets.importer` does not exist.

- [ ] **Step 3: Implement the allow-list importer**

Create `src/autococ/assets/__init__.py`:

```python
from autococ.assets.importer import AssetImporter, AssetManifest, AssetRecord

__all__ = ["AssetImporter", "AssetManifest", "AssetRecord"]
```

Create `src/autococ/assets/importer.py`:

```python
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AssetRecord:
    relative_path: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class AssetManifest:
    source: str
    files: tuple[AssetRecord, ...]


class AssetImporter:
    default_names = {"config.json", "coords.json", "clan_games.json"}

    def import_from(self, source: Path, destination: Path) -> AssetManifest:
        records: list[AssetRecord] = []
        template_root = source / "templates"
        for path in sorted(template_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(template_root)
            prefix = Path("models") if relative.parts[0] == "models" else Path("templates")
            target_relative = prefix / (
                Path(*relative.parts[1:]) if relative.parts[0] == "models" else relative
            )
            records.append(self._copy(path, destination / target_relative, target_relative))

        defaults_root = source / "bin" / "bin" / "user_configs" / "default"
        for name in sorted(self.default_names):
            path = defaults_root / name
            if path.exists():
                relative = Path("defaults") / name
                records.append(self._copy(path, destination / relative, relative))

        custom_combos = source / "bin" / "bin" / "user_configs" / "custom_combos.json"
        if custom_combos.exists():
            relative = Path("defaults") / "custom_combos.json"
            records.append(self._copy(custom_combos, destination / relative, relative))

        manifest = AssetManifest(str(source.resolve()), tuple(records))
        manifest_path = destination / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "source": manifest.source,
                    "files": [asdict(record) for record in manifest.files],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest

    def _copy(self, source: Path, target: Path, relative: Path) -> AssetRecord:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        data = target.read_bytes()
        return AssetRecord(
            relative_path=relative.as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
        )
```

Create `scripts/import_reference_assets.py`:

```python
import argparse
from pathlib import Path

from autococ.assets.importer import AssetImporter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", default=Path("assets"), type=Path)
    arguments = parser.parse_args()
    manifest = AssetImporter().import_from(arguments.source, arguments.destination)
    print(f"Imported {len(manifest.files)} approved files")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests, import approved assets, and inspect the manifest**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/assets/test_importer.py -v
.\.venv\Scripts\python.exe scripts/import_reference_assets.py --source D:\COC\AutoCOCVN --destination assets
.\.venv\Scripts\python.exe -c "import json; from pathlib import Path; data=json.loads(Path('assets/manifest.json').read_text(encoding='utf-8')); assert data['files']; assert all(not f['relative_path'].endswith(('.pyd','.exe','.dll')) for f in data['files']); print(len(data['files']))"
```

Expected: test passes, importer reports approved files, manifest assertion exits `0`, and no compiled executable is present under `assets`.

- [ ] **Step 5: Commit importer and approved assets**

```powershell
git add src/autococ/assets scripts/import_reference_assets.py tests/assets assets
git commit -m "feat: import approved reference assets"
```

---

### Task 7: Dashboard View Model and CustomTkinter Shell

**Files:**
- Create: `src/autococ/ui/__init__.py`
- Create: `src/autococ/ui/view_model.py`
- Create: `src/autococ/ui/app.py`
- Create: `tests/ui/test_view_model.py`

**Interfaces:**
- Consumes: `AppConfig`, `ConfigStore`, `BotController`, `EventBus`, `DeviceCandidate`, `MuMuAdapter`.
- Produces: `DashboardViewModel.refresh_devices()`, `connect_selected()`, `capture_preview()`.
- Produces: `AutoCOCApp` that polls the event bus using `after()`.

- [ ] **Step 1: Write view-model tests with a fake adapter**

Create `tests/ui/test_view_model.py`:

```python
from pathlib import Path

from autococ.config.models import AppConfig
from autococ.config.store import ConfigStore
from autococ.emulators.mumu import DeviceCandidate
from autococ.ui.view_model import DashboardViewModel


class FakeSession:
    serial = "127.0.0.1:7555"

    def screen_size(self) -> object:
        return type("Size", (), {"width": 1600, "height": 900})()

    def capture_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfixture"


class FakeAdapter:
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        return [DeviceCandidate("127.0.0.1:7555", True, "adb")]

    def connect(self, candidate: DeviceCandidate) -> FakeSession:
        return FakeSession()


def test_view_model_connects_and_exposes_device_state(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "app.json")
    view_model = DashboardViewModel(store, FakeAdapter())

    candidates = view_model.refresh_devices()
    view_model.connect_selected(candidates[0])

    assert view_model.status == "Đã kết nối"
    assert view_model.endpoint == "127.0.0.1:7555"
    assert view_model.resolution == "1600 × 900"
    assert view_model.capture_preview().startswith(b"\x89PNG")
    assert store.load() == AppConfig()
```

- [ ] **Step 2: Run the view-model test and verify failure**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ui/test_view_model.py -v
```

Expected: collection fails because `autococ.ui.view_model` does not exist.

- [ ] **Step 3: Implement the dashboard view model**

Create `src/autococ/ui/__init__.py`:

```python
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel

__all__ = ["AutoCOCApp", "DashboardViewModel"]
```

Create `src/autococ/ui/view_model.py`:

```python
from typing import Protocol

from autococ.config.models import AppConfig
from autococ.config.store import ConfigStore
from autococ.emulators.mumu import DeviceCandidate


class ConnectedSession(Protocol):
    serial: str

    def screen_size(self) -> object: ...

    def capture_png(self) -> bytes: ...


class EmulatorAdapter(Protocol):
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]: ...

    def connect(self, candidate: DeviceCandidate) -> ConnectedSession: ...


class DashboardViewModel:
    def __init__(self, store: ConfigStore, adapter: EmulatorAdapter) -> None:
        self.store = store
        self.adapter = adapter
        self.config: AppConfig = store.load()
        self.status = "Chưa kết nối"
        self.endpoint = "—"
        self.resolution = "—"
        self._session: ConnectedSession | None = None

    def refresh_devices(self) -> list[DeviceCandidate]:
        return self.adapter.discover(self.config.manual_adb_endpoint)

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        session = self.adapter.connect(candidate)
        size = session.screen_size()
        width = int(getattr(size, "width"))
        height = int(getattr(size, "height"))
        self._session = session
        self.status = "Đã kết nối"
        self.endpoint = candidate.endpoint
        self.resolution = f"{width} × {height}"

    def capture_preview(self) -> bytes:
        if self._session is None:
            raise RuntimeError("MuMuPlayer chưa kết nối")
        return self._session.capture_png()

    def save(self) -> None:
        self.store.save(self.config)
```

- [ ] **Step 4: Implement the approved GUI shell**

Create `src/autococ/ui/app.py`:

```python
from io import BytesIO
from tkinter import messagebox

import customtkinter as ctk
from PIL import Image

from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate
from autococ.ui.view_model import DashboardViewModel


class AutoCOCApp(ctk.CTk):
    def __init__(self, view_model: DashboardViewModel) -> None:
        super().__init__()
        self.view_model = view_model
        self.resource_variables: dict[str, ctk.StringVar] = {}
        self.title("COC Auto Python")
        self.geometry("1500x880")
        self.minsize(1200, 760)
        ctk.set_appearance_mode("dark")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_navigation()
        self._build_main_page()
        self.after(250, self._refresh_status)

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="COC Auto Python", font=("", 20, "bold")).pack(
            side="left", padx=18, pady=14
        )
        self.mode = ctk.CTkOptionMenu(
            header,
            values=["Làng chính", "Làng đêm", "Trò chơi Hội"],
            command=self._mode_changed,
        )
        self.mode.pack(side="left", padx=18)
        self.status_label = ctk.CTkLabel(header, text="MuMu: Chưa kết nối")
        self.status_label.pack(side="left", padx=12)
        self.endpoint_label = ctk.CTkLabel(header, text="—")
        self.endpoint_label.pack(side="left", padx=12)
        self.resolution_label = ctk.CTkLabel(header, text="—")
        self.resolution_label.pack(side="left", padx=12)
        ctk.CTkButton(header, text="Kết nối", command=self._connect).pack(
            side="right", padx=18
        )
        ctk.CTkButton(header, text="Dừng", fg_color="#b83232", state="disabled").pack(
            side="right", padx=6
        )
        ctk.CTkButton(header, text="Tạm dừng", state="disabled").pack(
            side="right", padx=6
        )
        ctk.CTkButton(header, text="Bắt đầu", state="disabled").pack(
            side="right", padx=6
        )

    def _build_navigation(self) -> None:
        navigation = ctk.CTkFrame(self, width=210, corner_radius=0)
        navigation.grid(row=1, column=0, sticky="nsw")
        for label in [
            "Tổng quan",
            "Làng chính",
            "Làng đêm",
            "Trò chơi Hội",
            "Combo",
            "Cài đặt",
        ]:
            ctk.CTkButton(
                navigation,
                text=label,
                anchor="w",
                fg_color="transparent",
            ).pack(fill="x", padx=12, pady=6)

    def _build_main_page(self) -> None:
        page = ctk.CTkFrame(self)
        page.grid(row=1, column=1, sticky="nsew", padx=12, pady=12)
        page.grid_columnconfigure((0, 1), weight=1)
        page.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(
            page,
            text="Cấu hình Làng chính",
            font=("", 24, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=12)
        settings = ctk.CTkScrollableFrame(page)
        settings.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self._build_resource_settings(settings)
        self._build_wall_settings(settings)
        monitor = ctk.CTkFrame(page)
        monitor.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        ctk.CTkLabel(monitor, text="Giám sát", font=("", 18, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        self.preview = ctk.CTkLabel(
            monitor,
            text="Kết nối MuMuPlayer để xem màn hình",
            width=600,
            height=340,
        )
        self.preview.pack(fill="both", expand=True, padx=12, pady=12)
        ctk.CTkButton(
            monitor,
            text="Chụp màn hình",
            command=self._capture,
        ).pack(pady=10)

    def _build_resource_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(section, text="Ngưỡng tài nguyên", font=("", 17, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        values = [
            ("Vàng tối thiểu", "min_gold", self.view_model.config.main_village.min_gold),
            ("Dầu tối thiểu", "min_elixir", self.view_model.config.main_village.min_elixir),
            (
                "Dầu đen tối thiểu",
                "min_dark_elixir",
                self.view_model.config.main_village.min_dark_elixir,
            ),
            (
                "Tổng vàng + dầu",
                "min_gold_elixir_sum",
                self.view_model.config.main_village.min_gold_elixir_sum,
            ),
        ]
        for label, field, value in values:
            row = ctk.CTkFrame(section, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=4)
            ctk.CTkLabel(row, text=label, width=180, anchor="w").pack(side="left")
            variable = ctk.StringVar(value=str(value))
            self.resource_variables[field] = variable
            entry = ctk.CTkEntry(row, textvariable=variable)
            entry.pack(side="left", fill="x", expand=True)
            entry.bind("<FocusOut>", self._save_main_settings)

    def _build_wall_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(section, text="Tự động nâng tường", font=("", 17, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        policy = self.view_model.config.main_village.wall
        self.wall_enabled = ctk.BooleanVar(value=policy.enabled)
        self.wall_after_enabled = ctk.BooleanVar(value=policy.after_attacks_enabled)
        self.wall_full_enabled = ctk.BooleanVar(value=policy.when_resource_full_enabled)
        self.wall_after_count = ctk.StringVar(value=str(policy.after_attacks_count))
        self.wall_resource = ctk.StringVar(
            value={"gold": "Vàng", "elixir": "Dầu", "both": "Cả hai"}[
                policy.resource_mode.value
            ]
        )
        ctk.CTkCheckBox(
            section,
            text="Bật",
            variable=self.wall_enabled,
            command=self._save_wall_settings,
        ).pack(anchor="w", padx=12, pady=6)
        attack_row = ctk.CTkFrame(section, fg_color="transparent")
        attack_row.pack(fill="x", padx=12, pady=6)
        ctk.CTkCheckBox(
            attack_row,
            text="Sau X trận",
            variable=self.wall_after_enabled,
            command=self._save_wall_settings,
        ).pack(side="left")
        attack_entry = ctk.CTkEntry(
            attack_row,
            width=90,
            textvariable=self.wall_after_count,
        )
        attack_entry.pack(side="left", padx=10)
        attack_entry.bind("<FocusOut>", self._save_wall_settings)
        ctk.CTkCheckBox(
            section,
            text="Khi đầy tài nguyên",
            variable=self.wall_full_enabled,
            command=self._save_wall_settings,
        ).pack(anchor="w", padx=12, pady=6)
        ctk.CTkSegmentedButton(
            section,
            values=["Vàng", "Dầu", "Cả hai"],
            variable=self.wall_resource,
            command=lambda _: self._save_wall_settings(),
        ).pack(fill="x", padx=12, pady=10)
        ctk.CTkLabel(section, text="Một trong hai điều kiện").pack(
            anchor="w", padx=12, pady=2
        )
        ctk.CTkLabel(section, text="Ưu tiên tường cấp thấp nhất").pack(
            anchor="w", padx=12, pady=8
        )

    def _save_main_settings(self, event: object | None = None) -> None:
        try:
            settings = self.view_model.config.main_village
            settings.min_gold = int(self.resource_variables["min_gold"].get())
            settings.min_elixir = int(self.resource_variables["min_elixir"].get())
            settings.min_dark_elixir = int(
                self.resource_variables["min_dark_elixir"].get()
            )
            settings.min_gold_elixir_sum = int(
                self.resource_variables["min_gold_elixir_sum"].get()
            )
            self.view_model.save()
        except ValueError:
            messagebox.showerror("Cấu hình không hợp lệ", "Ngưỡng phải là số nguyên.")

    def _save_wall_settings(self, event: object | None = None) -> None:
        try:
            policy = self.view_model.config.main_village.wall
            policy.enabled = self.wall_enabled.get()
            policy.after_attacks_enabled = self.wall_after_enabled.get()
            policy.when_resource_full_enabled = self.wall_full_enabled.get()
            policy.after_attacks_count = int(self.wall_after_count.get())
            policy.resource_mode = {
                "Vàng": WallResourceMode.GOLD,
                "Dầu": WallResourceMode.ELIXIR,
                "Cả hai": WallResourceMode.BOTH,
            }[self.wall_resource.get()]
            self.view_model.save()
        except ValueError:
            messagebox.showerror(
                "Cấu hình không hợp lệ",
                "Số trận phải là số nguyên lớn hơn 0.",
            )

    def _mode_changed(self, label: str) -> None:
        mapping = {
            "Làng chính": BotMode.MAIN_VILLAGE,
            "Làng đêm": BotMode.BUILDER_BASE,
            "Trò chơi Hội": BotMode.CLAN_GAMES,
        }
        self.view_model.config.selected_mode = mapping[label]
        self.view_model.save()

    def _connect(self) -> None:
        try:
            candidates = self.view_model.refresh_devices()
            if not candidates:
                raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
            self.view_model.connect_selected(candidates[0])
        except Exception as error:
            messagebox.showerror("Kết nối thất bại", str(error))

    def _capture(self) -> None:
        try:
            image = Image.open(BytesIO(self.view_model.capture_preview()))
            image.thumbnail((700, 400))
            rendered = ctk.CTkImage(image, size=image.size)
            self.preview.configure(image=rendered, text="")
            self.preview.image = rendered
        except Exception as error:
            messagebox.showerror("Chụp màn hình thất bại", str(error))

    def _refresh_status(self) -> None:
        self.status_label.configure(text=f"MuMu: {self.view_model.status}")
        self.endpoint_label.configure(text=self.view_model.endpoint)
        self.resolution_label.configure(text=self.view_model.resolution)
        self.after(250, self._refresh_status)
```

- [ ] **Step 5: Run view-model tests and static checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ui/test_view_model.py -v
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 6: Commit the dashboard**

```powershell
git add src/autococ/ui tests/ui
git commit -m "feat: add MuMu dashboard shell"
```

---

### Task 8: Diagnostic Entry Point and Foundation Verification

**Files:**
- Create: `src/autococ/__main__.py`
- Create: `tests/test_diagnostics.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `AdbRunner`, `MuMuAdapter`, `DashboardViewModel`, `AutoCOCApp`, `ConfigStore`.
- Produces: `build_view_model(base_dir: Path) -> DashboardViewModel`.
- Produces: `run_diagnostics(view_model, output: Path) -> Path`.

- [ ] **Step 1: Write diagnostic test**

Create `tests/test_diagnostics.py`:

```python
from pathlib import Path

from autococ.__main__ import run_diagnostics
from autococ.emulators.mumu import DeviceCandidate


class FakeViewModel:
    def refresh_devices(self) -> list[DeviceCandidate]:
        return [DeviceCandidate("127.0.0.1:7555", True, "adb")]

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        assert candidate.endpoint == "127.0.0.1:7555"

    def capture_preview(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfixture"


def test_diagnostics_writes_screenshot(tmp_path: Path) -> None:
    result = run_diagnostics(FakeViewModel(), tmp_path / "mumu.png")

    assert result.read_bytes().startswith(b"\x89PNG")
```

- [ ] **Step 2: Run the diagnostic test and verify failure**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_diagnostics.py -v
```

Expected: import fails because `autococ.__main__` does not exist.

- [ ] **Step 3: Implement the application entry point**

Create `src/autococ/__main__.py`:

```python
import argparse
import shutil
from pathlib import Path
from typing import Protocol

from autococ.adb.runner import AdbRunner
from autococ.config.store import ConfigStore
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel


class DiagnosticViewModel(Protocol):
    def refresh_devices(self) -> list[DeviceCandidate]: ...

    def connect_selected(self, candidate: DeviceCandidate) -> None: ...

    def capture_preview(self) -> bytes: ...


def resolve_adb() -> Path:
    discovered = shutil.which("adb")
    if discovered is not None:
        return Path(discovered)
    bundled = Path("tools") / "adb" / "adb.exe"
    if bundled.exists():
        return bundled
    raise RuntimeError("Không tìm thấy adb.exe trong PATH hoặc tools/adb")


def build_view_model(base_dir: Path) -> DashboardViewModel:
    store = ConfigStore(base_dir / "data" / "app.json")
    runner = AdbRunner(resolve_adb())
    return DashboardViewModel(store, MuMuAdapter(runner))


def run_diagnostics(view_model: DiagnosticViewModel, output: Path) -> Path:
    candidates = view_model.refresh_devices()
    if not candidates:
        raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
    view_model.connect_selected(candidates[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(view_model.capture_preview())
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=Path("diagnostics") / "mumu.png",
    )
    arguments = parser.parse_args()
    view_model = build_view_model(Path.cwd())
    if arguments.diagnose:
        path = run_diagnostics(view_model, arguments.diagnostic_output)
        print(path.resolve())
        return
    AutoCOCApp(view_model).mainloop()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Add exact setup and verification instructions**

Append to `README.md`:

````markdown
## Development

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\python.exe scripts/import_reference_assets.py `
  --source D:\COC\AutoCOCVN `
  --destination assets
.\.venv\Scripts\python.exe -m autococ
```

Run a read-only connection and screenshot diagnostic:

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose
```

The foundation does not perform taps, swipes, battles, or upgrades.
````

- [ ] **Step 5: Run the complete automated verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=autococ --cov-report=term-missing -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`; application modules have at least 85% statement coverage for the foundation.

- [ ] **Step 6: Run the manual MuMu diagnostic**

Precondition: one current MuMuPlayer instance is running with ADB enabled.

Run:

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose
```

Expected:

- The command prints an absolute PNG path.
- The image opens successfully and shows the current MuMuPlayer screen.
- `data/app.json` exists.
- No tap, swipe, package launch, or battle action occurs.

- [ ] **Step 7: Launch and visually inspect the GUI**

Run:

```powershell
.\.venv\Scripts\python.exe -m autococ
```

Expected:

- The approved Vietnamese tabs and Main Village settings are visible.
- No Smart mode exists.
- Connect updates endpoint and resolution.
- Capture Screenshot renders the MuMu frame.
- Start, Pause, and Stop remain disabled because battle engines are outside this plan.

- [ ] **Step 8: Commit the verified foundation**

```powershell
git add src/autococ/__main__.py tests/test_diagnostics.py README.md
git commit -m "feat: complete MuMu dashboard foundation"
```

## Final Plan Verification

Run:

```powershell
git status --short
.\.venv\Scripts\python.exe -m pytest --cov=autococ --cov-report=term-missing -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
```

Expected:

- Clean working tree.
- All tests pass.
- Foundation statement coverage is at least 85%.
- Ruff and mypy exit `0`.
