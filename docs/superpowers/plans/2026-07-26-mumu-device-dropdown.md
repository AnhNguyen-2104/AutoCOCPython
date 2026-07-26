# MuMu Device Dropdown Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace manual endpoint typing with a non-blocking, automatically populated dropdown containing every verified online MuMuPlayer endpoint.

**Architecture:** `MuMuAdapter` will expose a filtered online-device operation while retaining its evidence-based discovery and diagnostic selector. `DashboardViewModel` will own the current candidate map and persisted preferred endpoint. A small daemon-thread `DeviceScanCoordinator` will isolate background scanning from Tk, and `AutoCOCApp` will render scanning/found/empty/error states and connect only the exact selected candidate.

**Tech Stack:** Python 3.12, CustomTkinter, typed ADB subprocess layer, Pydantic configuration, Pytest, Ruff, strict mypy.

## Global Constraints

- Show only MuMu endpoints that are online and confirmed as `state=device`.
- Exclude offline transports, generic phones, unrelated emulators, and non-ADB MuMu listener ports.
- Treat the persisted endpoint only as an ordering hint among process-verified
  MuMu results; it must never grant trust to a generic online ADB device.
- Scan automatically once when the dashboard opens and expose a **Quét lại** button.
- Do not run ADB probing on the Tk event thread.
- Never start more than one device scan at a time.
- Never update Tk widgets after application teardown.
- Preserve the selected endpoint while it remains online; otherwise prefer the persisted endpoint, then the first deterministic result.
- Connect to exactly the endpoint selected in the dropdown; never silently substitute another device.
- Preserve the public typed ADB boundary: `list_devices`, `connect`, `wm_size`, and `screencap` only.
- Do not add tap, swipe, package-launch, battle, upgrade, generic shell, or generic exec-out behavior.
- Keep Python compatibility at `>=3.12,<3.13`.
- Keep statement coverage at or above 85%; Ruff and strict mypy must pass.

---

### Task 1: Verified Online Candidates and Exact ViewModel Selection

**Files:**
- Modify: `src/autococ/emulators/mumu.py`
- Modify: `src/autococ/ui/view_model.py`
- Modify: `tests/emulators/test_mumu.py`
- Modify: `tests/ui/test_view_model.py`

**Interfaces:**
- Consumes: `MuMuAdapter.discover(preferred_endpoint)`, `DeviceCandidate`, `ConfigStore`.
- Produces: `MuMuAdapter.discover_online(preferred_endpoint) -> list[DeviceCandidate]`.
- Produces: `EmulatorAdapter.discover_online(preferred_endpoint)`.
- Produces: `DashboardViewModel.refresh_online_devices()`.
- Produces: `DashboardViewModel.apply_online_devices(candidates, current_endpoint)`.
- Produces: `DashboardViewModel.select_endpoint(endpoint)` and `candidate_for_endpoint(endpoint)`.

- [ ] **Step 1: Write failing adapter tests for dropdown eligibility**

Append to `tests/emulators/test_mumu.py`:

```python
def test_discover_online_returns_only_verified_connected_mumu_endpoints() -> None:
    runner = FakeRunner(
        devices=[
            AdbDevice("phone-serial", "device", "product:phone"),
            AdbDevice("127.0.0.1:9999", "offline", "product:MuMu"),
        ],
        responsive_endpoints={"127.0.0.1:7555", "127.0.0.1:16384"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [16384, 7555, 60982])

    assert adapter.discover_online() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process"),
    ]


def test_discover_online_prefers_only_a_process_verified_endpoint() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("phone-serial", "device", "product:phone")],
        responsive_endpoints={"127.0.0.1:7555", "127.0.0.1:16384"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [7555, 16384])

    assert adapter.discover_online("127.0.0.1:16384") == [
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process"),
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
    ]


def test_discover_online_rejects_a_persisted_generic_adb_endpoint() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("phone-serial", "device", "product:phone")]
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [])

    assert adapter.discover_online("phone-serial") == []
```

- [ ] **Step 2: Run the adapter tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests/emulators/test_mumu.py::test_discover_online_returns_only_verified_connected_mumu_endpoints `
  tests/emulators/test_mumu.py::test_discover_online_prefers_only_a_process_verified_endpoint `
  tests/emulators/test_mumu.py::test_discover_online_rejects_a_persisted_generic_adb_endpoint -v
```

Expected: all three tests fail because `MuMuAdapter.discover_online` does not
exist.

- [ ] **Step 3: Implement filtered online discovery**

Add to `MuMuAdapter` in `src/autococ/emulators/mumu.py`:

```python
    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]:
        candidates = [
            candidate
            for candidate in self.discover()
            if candidate.connected and candidate.source == "process"
        ]
        if preferred_endpoint is not None:
            candidates.sort(
                key=lambda candidate: candidate.endpoint != preferred_endpoint
            )
        return candidates
```

This method must preserve the deterministic order produced by `discover()` and
must not include `source="adb"` candidates.

- [ ] **Step 4: Run the adapter tests and verify GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/emulators/test_mumu.py -v
```

Expected: all emulator tests pass.

- [ ] **Step 5: Write failing ViewModel tests for selection and persistence**

Update `FakeAdapter` in `tests/ui/test_view_model.py`:

```python
    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]:
        del preferred_endpoint
        return [
            DeviceCandidate("127.0.0.1:7555", True, "process"),
            DeviceCandidate("127.0.0.1:16384", True, "process"),
        ]
```

Append:

```python
def test_view_model_preserves_current_online_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidates = view_model.refresh_online_devices()

    selected = view_model.apply_online_devices(
        candidates,
        current_endpoint="127.0.0.1:16384",
    )

    assert selected == "127.0.0.1:16384"
    assert view_model.config.manual_adb_endpoint == "127.0.0.1:16384"
    assert view_model.candidate_for_endpoint(selected).endpoint == selected


def test_view_model_prefers_persisted_endpoint_then_first_result(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "app.json")
    view_model = DashboardViewModel(store, FakeAdapter())
    view_model.set_manual_adb_endpoint("127.0.0.1:16384")
    candidates = view_model.refresh_online_devices()

    assert view_model.apply_online_devices(candidates, current_endpoint=None) == (
        "127.0.0.1:16384"
    )

    selected = view_model.apply_online_devices(
        [DeviceCandidate("127.0.0.1:7555", True, "process")],
        current_endpoint="127.0.0.1:16384",
    )

    assert selected == "127.0.0.1:7555"
    assert store.load().manual_adb_endpoint == "127.0.0.1:7555"


def test_view_model_empty_scan_keeps_preference_but_has_no_candidate(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    view_model.set_manual_adb_endpoint("127.0.0.1:7555")

    assert view_model.apply_online_devices([], current_endpoint=None) is None
    assert view_model.config.manual_adb_endpoint == "127.0.0.1:7555"

    with pytest.raises(RuntimeError, match="không còn online"):
        view_model.candidate_for_endpoint("127.0.0.1:7555")
```

- [ ] **Step 6: Run the ViewModel tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests/ui/test_view_model.py::test_view_model_preserves_current_online_endpoint `
  tests/ui/test_view_model.py::test_view_model_prefers_persisted_endpoint_then_first_result `
  tests/ui/test_view_model.py::test_view_model_empty_scan_keeps_preference_but_has_no_candidate -v
```

Expected: tests fail because the online refresh, apply, and candidate lookup
methods do not exist.

- [ ] **Step 7: Implement exact endpoint selection in the ViewModel**

Extend `EmulatorAdapter` in `src/autococ/ui/view_model.py`:

```python
    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]: ...
```

Initialize the candidate map in `DashboardViewModel.__init__`:

```python
        self._online_candidates: dict[str, DeviceCandidate] = {}
```

Add:

```python
    def refresh_online_devices(self) -> list[DeviceCandidate]:
        return self.adapter.discover_online(self.config.manual_adb_endpoint)

    def apply_online_devices(
        self,
        candidates: list[DeviceCandidate],
        current_endpoint: str | None,
    ) -> str | None:
        self._online_candidates = {
            candidate.endpoint: candidate
            for candidate in candidates
            if candidate.connected
        }
        if not self._online_candidates:
            return None

        preferred = self.config.manual_adb_endpoint
        selected = next(
            (
                endpoint
                for endpoint in (current_endpoint, preferred)
                if endpoint is not None and endpoint in self._online_candidates
            ),
            next(iter(self._online_candidates)),
        )
        self.select_endpoint(selected)
        return selected

    def select_endpoint(self, endpoint: str) -> None:
        if endpoint not in self._online_candidates:
            raise RuntimeError(f"Thiết bị MuMuPlayer {endpoint} không còn online")
        if self.config.manual_adb_endpoint != endpoint:
            self.config.manual_adb_endpoint = endpoint
            self.save()

    def candidate_for_endpoint(self, endpoint: str) -> DeviceCandidate:
        try:
            return self._online_candidates[endpoint]
        except KeyError as error:
            raise RuntimeError(
                f"Thiết bị MuMuPlayer {endpoint} không còn online"
            ) from error
```

- [ ] **Step 8: Run Task 1 verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/emulators/test_mumu.py tests/ui/test_view_model.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 9: Commit Task 1**

```powershell
git add src/autococ/emulators/mumu.py src/autococ/ui/view_model.py `
  tests/emulators/test_mumu.py tests/ui/test_view_model.py
git commit -m "feat: enumerate verified MuMu devices"
```

---

### Task 2: Non-Blocking Device Scan Coordinator

**Files:**
- Create: `src/autococ/ui/device_scan.py`
- Create: `tests/ui/test_device_scan.py`
- Modify: `src/autococ/ui/__init__.py`

**Interfaces:**
- Consumes: a zero-argument callable returning `list[DeviceCandidate]`.
- Produces: `DeviceScanResult(generation, candidates, error)`.
- Produces: `DeviceScanCoordinator.start()`, `poll()`, `close()`, and `active`.
- Uses one daemon thread per accepted scan and a thread-safe result queue.

- [ ] **Step 1: Write coordinator lifecycle tests**

Create `tests/ui/test_device_scan.py`:

```python
from threading import Event
from time import monotonic

from autococ.emulators.mumu import DeviceCandidate
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult


def wait_for_result(
    coordinator: DeviceScanCoordinator,
    timeout: float = 1.0,
) -> DeviceScanResult:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = coordinator.poll()
        if result is not None:
            return result
        Event().wait(0.005)
    raise AssertionError("device scan result was not published before timeout")


def test_scan_runs_in_background_and_rejects_overlap() -> None:
    release = Event()
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        release.wait(timeout=1)
        finished.set()
        return [DeviceCandidate("127.0.0.1:7555", True, "process")]

    coordinator = DeviceScanCoordinator(scan)

    assert coordinator.start() is True
    assert coordinator.start() is False
    assert coordinator.active is True

    release.set()
    assert finished.wait(timeout=1)
    result = wait_for_result(coordinator)

    assert result is not None
    assert result.error is None
    assert result.candidates == (
        DeviceCandidate("127.0.0.1:7555", True, "process"),
    )
    assert coordinator.active is False


def test_scan_captures_errors_without_raising_on_ui_thread() -> None:
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        try:
            raise RuntimeError("ADB unavailable")
        finally:
            finished.set()

    coordinator = DeviceScanCoordinator(scan)
    assert coordinator.start() is True
    assert finished.wait(timeout=1)

    result = wait_for_result(coordinator)

    assert result is not None
    assert isinstance(result.error, RuntimeError)
    assert str(result.error) == "ADB unavailable"
    assert result.candidates == ()


def test_close_discards_a_late_background_result() -> None:
    release = Event()
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        release.wait(timeout=1)
        finished.set()
        return [DeviceCandidate("127.0.0.1:7555", True, "process")]

    coordinator = DeviceScanCoordinator(scan)
    assert coordinator.start() is True
    coordinator.close()
    release.set()
    assert finished.wait(timeout=1)

    assert coordinator.poll() is None
    assert coordinator.start() is False
```

- [ ] **Step 2: Run coordinator tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ui/test_device_scan.py -v
```

Expected: collection fails because `autococ.ui.device_scan` does not exist.

- [ ] **Step 3: Implement the coordinator**

Create `src/autococ/ui/device_scan.py`:

```python
from collections.abc import Callable
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Lock, Thread

from autococ.emulators.mumu import DeviceCandidate


@dataclass(frozen=True, slots=True)
class DeviceScanResult:
    generation: int
    candidates: tuple[DeviceCandidate, ...] = ()
    error: Exception | None = None


class DeviceScanCoordinator:
    def __init__(self, scan: Callable[[], list[DeviceCandidate]]) -> None:
        self._scan = scan
        self._lock = Lock()
        self._results: SimpleQueue[DeviceScanResult] = SimpleQueue()
        self._generation = 0
        self._active = False
        self._closed = False

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def start(self) -> bool:
        with self._lock:
            if self._closed or self._active:
                return False
            self._generation += 1
            generation = self._generation
            self._active = True
        Thread(
            target=self._run,
            args=(generation,),
            name="autococ-device-scan",
            daemon=True,
        ).start()
        return True

    def _run(self, generation: int) -> None:
        try:
            result = DeviceScanResult(
                generation=generation,
                candidates=tuple(self._scan()),
            )
        except Exception as error:
            result = DeviceScanResult(generation=generation, error=error)
        self._results.put(result)

    def poll(self) -> DeviceScanResult | None:
        while True:
            try:
                result = self._results.get_nowait()
            except Empty:
                return None
            with self._lock:
                if self._closed or result.generation != self._generation:
                    continue
                self._active = False
                return result

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            self._active = False
```

Replace `src/autococ/ui/__init__.py` with:

```python
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel

__all__ = [
    "AutoCOCApp",
    "DashboardViewModel",
    "DeviceScanCoordinator",
    "DeviceScanResult",
]
```

- [ ] **Step 4: Run Task 2 verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ui/test_device_scan.py -v
.\.venv\Scripts\python.exe -m pytest tests/ui -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Expected: all commands exit `0`.

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/autococ/ui/device_scan.py src/autococ/ui/__init__.py `
  tests/ui/test_device_scan.py
git commit -m "feat: scan MuMu devices off the UI thread"
```

---

### Task 3: Dropdown, Automatic Scan, Rescan, and Exact Connect

**Files:**
- Modify: `src/autococ/ui/app.py`
- Modify: `tests/ui/test_view_model.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `DeviceScanCoordinator`, `DeviceScanResult`,
  `DashboardViewModel.refresh_online_devices()`,
  `apply_online_devices()`, `select_endpoint()`, and
  `candidate_for_endpoint()`.
- Produces: automatic startup scan, **Quét lại**, dropdown state rendering,
  and exact selected-candidate connection.

- [ ] **Step 1: Write headless UI tests for scan-state rendering**

Add imports to `tests/ui/test_view_model.py`:

```python
from autococ.ui.device_scan import DeviceScanResult
```

Add the following helper inside the test file:

```python
class RecordingWidget:
    def __init__(self) -> None:
        self.configurations: list[dict[str, object]] = []

    def configure(self, **values: object) -> None:
        self.configurations.append(values)
```

Append:

```python
def test_app_applies_scan_result_and_preserves_selected_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: "127.0.0.1:16384",
                set=lambda value: selected_values.append(value),
            ),
            _render_device_controls=lambda selected=None: (
                AutoCOCApp._render_device_controls(app, selected)
            ),
        ),
    )
    result = DeviceScanResult(
        generation=1,
        candidates=(
            DeviceCandidate("127.0.0.1:7555", True, "process"),
            DeviceCandidate("127.0.0.1:16384", True, "process"),
        ),
    )

    AutoCOCApp._apply_device_scan_result(app, result)

    assert app._device_endpoints == (
        "127.0.0.1:7555",
        "127.0.0.1:16384",
    )
    assert selected_values[-1] == "127.0.0.1:16384"
    assert menu.configurations[-1] == {
        "values": ["127.0.0.1:7555", "127.0.0.1:16384"],
        "state": "normal",
    }
    assert connect_button.configurations[-1] == {"state": "normal"}
    assert scan_button.configurations[-1] == {"state": "normal"}


def test_app_empty_scan_disables_dropdown_and_connect(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: "",
                set=lambda value: selected_values.append(value),
            ),
            _render_device_controls=lambda selected=None: (
                AutoCOCApp._render_device_controls(app, selected)
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(
        app,
        DeviceScanResult(generation=1),
    )

    assert selected_values[-1] == "Không tìm thấy MuMu online"
    assert menu.configurations[-1] == {
        "values": ["Không tìm thấy MuMu online"],
        "state": "disabled",
    }
    assert connect_button.configurations[-1] == {"state": "disabled"}
    assert scan_button.configurations[-1] == {"state": "normal"}


def test_app_scan_error_clears_stale_devices_and_reports_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    selected_values: list[str] = []
    shown_errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "autococ.ui.app.messagebox.showerror",
        lambda title, message: shown_errors.append((title, message)),
    )
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=("127.0.0.1:7555",),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: "127.0.0.1:7555",
                set=lambda value: selected_values.append(value),
            ),
            _render_device_controls=lambda selected=None: (
                AutoCOCApp._render_device_controls(app, selected)
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(
        app,
        DeviceScanResult(generation=1, error=RuntimeError("ADB unavailable")),
    )

    assert app._device_endpoints == ()
    assert selected_values[-1] == "Không tìm thấy MuMu online"
    assert connect_button.configurations[-1] == {"state": "disabled"}
    assert shown_errors == [("Quét MuMu thất bại", "ADB unavailable")]


def test_app_connects_exact_dropdown_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidates = view_model.refresh_online_devices()
    view_model.apply_online_devices(candidates, current_endpoint=None)
    connected: list[str] = []
    view_model.connect_selected = lambda candidate: connected.append(candidate.endpoint)  # type: ignore[method-assign]
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=view_model,
            device_endpoint=SimpleNamespace(get=lambda: "127.0.0.1:16384"),
        ),
    )

    AutoCOCApp._connect(app)

    assert connected == ["127.0.0.1:16384"]
```

- [ ] **Step 2: Run the new UI tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests/ui/test_view_model.py::test_app_applies_scan_result_and_preserves_selected_endpoint `
  tests/ui/test_view_model.py::test_app_empty_scan_disables_dropdown_and_connect `
  tests/ui/test_view_model.py::test_app_scan_error_clears_stale_devices_and_reports_error `
  tests/ui/test_view_model.py::test_app_connects_exact_dropdown_endpoint -v
```

Expected: tests fail because the scan result handler and dropdown-backed
connection behavior do not exist.

- [ ] **Step 3: Wire the scan coordinator into `AutoCOCApp`**

In `src/autococ/ui/app.py`, replace the selector import with:

```python
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult
```

Add constants:

```python
SCANNING_LABEL = "Đang quét…"
NO_DEVICES_LABEL = "Không tìm thấy MuMu online"
```

Before building widgets in `AutoCOCApp.__init__`, initialize:

```python
        self._device_endpoints: tuple[str, ...] = ()
        self._device_scan = DeviceScanCoordinator(
            self.view_model.refresh_online_devices
        )
```

Store the header connection button:

```python
        self.connect_button = ctk.CTkButton(
            header,
            text="Kết nối",
            command=self._connect,
            state="disabled",
        )
        self.connect_button.pack(side="right", padx=18)
```

After `_schedule_refresh()` in `__init__`, call:

```python
        self._start_device_scan()
```

- [ ] **Step 4: Replace the manual entry with dropdown and rescan controls**

Replace `_build_connection_settings` with:

```python
    def _build_connection_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(
            section,
            text="Thiết bị MuMuPlayer",
            font=("", 17, "bold"),
        ).pack(anchor="w", padx=12, pady=10)
        ctk.CTkLabel(
            section,
            text="Chỉ hiển thị thiết bị MuMu đang online và kết nối được.",
        ).pack(anchor="w", padx=12, pady=4)
        row = ctk.CTkFrame(section, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=10)
        current = self.view_model.config.manual_adb_endpoint or NO_DEVICES_LABEL
        self.device_endpoint = ctk.StringVar(value=current)
        self.device_menu = ctk.CTkOptionMenu(
            row,
            values=[NO_DEVICES_LABEL],
            variable=self.device_endpoint,
            command=self._device_selected,
            state="disabled",
        )
        self.device_menu.pack(side="left", fill="x", expand=True)
        self.scan_button = ctk.CTkButton(
            row,
            text="Quét lại",
            width=100,
            command=self._start_device_scan,
        )
        self.scan_button.pack(side="left", padx=(10, 0))
        self._render_device_controls()
```

Remove `manual_adb_endpoint`, `_save_manual_adb_endpoint`, and the free-text
entry binding from `AutoCOCApp`.

- [ ] **Step 5: Implement UI scan state and exact connection methods**

Add:

```python
    def _start_device_scan(self) -> None:
        if self._closed or not self._device_scan.start():
            return
        self.device_endpoint.set(SCANNING_LABEL)
        self.device_menu.configure(values=[SCANNING_LABEL], state="disabled")
        self.connect_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")

    def _poll_device_scan(self) -> None:
        result = self._device_scan.poll()
        if result is not None:
            self._apply_device_scan_result(result)

    def _apply_device_scan_result(self, result: DeviceScanResult) -> None:
        if self._closed:
            return
        current = self.device_endpoint.get()
        if current in {SCANNING_LABEL, NO_DEVICES_LABEL}:
            current = ""
        if result.error is not None:
            self._device_endpoints = ()
            self.view_model.apply_online_devices([], current_endpoint=None)
            self._render_device_controls()
            messagebox.showerror("Quét MuMu thất bại", str(result.error))
            return

        candidates = list(result.candidates)
        selected = self.view_model.apply_online_devices(
            candidates,
            current_endpoint=current or None,
        )
        self._device_endpoints = tuple(
            candidate.endpoint for candidate in candidates
        )
        self._render_device_controls(selected)

    def _render_device_controls(self, selected: str | None = None) -> None:
        if self._device_scan.active:
            self.device_endpoint.set(SCANNING_LABEL)
            self.device_menu.configure(
                values=[SCANNING_LABEL],
                state="disabled",
            )
            self.connect_button.configure(state="disabled")
            self.scan_button.configure(state="disabled")
            return
        if not self._device_endpoints:
            self.device_endpoint.set(NO_DEVICES_LABEL)
            self.device_menu.configure(
                values=[NO_DEVICES_LABEL],
                state="disabled",
            )
            self.connect_button.configure(state="disabled")
            self.scan_button.configure(state="normal")
            return
        endpoint = selected or self._device_endpoints[0]
        self.device_endpoint.set(endpoint)
        self.device_menu.configure(
            values=list(self._device_endpoints),
            state="normal",
        )
        self.connect_button.configure(state="normal")
        self.scan_button.configure(state="normal")

    def _device_selected(self, endpoint: str) -> None:
        if endpoint in self._device_endpoints:
            self.view_model.select_endpoint(endpoint)
```

At the start of `_refresh_status`, after the closed check, call:

```python
        self._poll_device_scan()
```

Add `_poll_device_scan=lambda: None` to every existing headless
`SimpleNamespace` fixture that calls `AutoCOCApp._refresh_status`.

Replace `_connect` with:

```python
    def _connect(self) -> None:
        try:
            endpoint = self.device_endpoint.get()
            candidate = self.view_model.candidate_for_endpoint(endpoint)
            self.view_model.connect_selected(candidate)
        except Exception as error:
            messagebox.showerror("Kết nối thất bại", str(error))
```

In `_begin_destroy`, before cancelling Tk refresh, add:

```python
        self._device_scan.close()
```

Update `test_app_cancels_poll_once_and_does_not_reschedule_after_destroy` with:

```python
    scan_closes: list[bool] = []
```

Add this member to its `SimpleNamespace`:

```python
            _device_scan=SimpleNamespace(
                close=lambda: scan_closes.append(True)
            ),
```

After the existing cancellation assertions, add:

```python
    assert scan_closes == [True]
```

- [ ] **Step 6: Run UI tests and fix only integration mismatches**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ui -v
```

Expected: all UI tests pass without constructing a real Tk window.

- [ ] **Step 7: Document automatic discovery**

Append to `README.md` after the launch command:

```markdown
When the dashboard opens, it scans for every MuMuPlayer endpoint that is online
and verified through ADB. Choose an endpoint from **Thiết bị MuMuPlayer** and
press **Kết nối**. Use **Quét lại** after starting or stopping a MuMu instance.
Offline endpoints and unrelated ADB devices are not shown.
```

- [ ] **Step 8: Run complete automated verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=autococ --cov-report=term-missing -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
uv lock --check
git diff --check
```

Expected:

- all tests pass;
- the single Windows symlink-permission skip may remain;
- statement coverage is at least 85%;
- Ruff, mypy, lock check, and diff check exit `0`.

- [ ] **Step 9: Run live UI/device smoke when MuMu is online**

Precondition: at least one MuMu Android VM is running.

Run:

```powershell
.\.venv\Scripts\python.exe -m autococ
```

Verify:

- the dropdown initially shows **Đang quét…**;
- every responsive MuMu endpoint appears once;
- no offline or generic ADB endpoint appears;
- selecting an endpoint and pressing **Kết nối** updates endpoint and
  resolution;
- **Quét lại** refreshes the snapshot;
- closing the app leaves no AutoCOC process.

If the VM is offline, record the external-state limitation and verify the empty
state instead; do not weaken selection safety.

- [ ] **Step 10: Commit Task 3**

```powershell
git add src/autococ/ui/app.py tests/ui/test_view_model.py README.md
git commit -m "feat: choose scanned MuMu endpoint"
```

## Final Verification

Run:

```powershell
git status --short
.\.venv\Scripts\python.exe -m pytest --cov=autococ --cov-report=term-missing -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy src
uv lock --check
git diff --check
```

Expected:

- clean working tree;
- all tests pass with coverage at least 85%;
- Ruff, strict mypy, lock, and diff checks pass.
