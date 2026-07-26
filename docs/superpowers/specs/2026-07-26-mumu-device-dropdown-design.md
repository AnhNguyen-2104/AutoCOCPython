# MuMu Device Dropdown Design

**Date:** 2026-07-26  
**Status:** Approved

## Goal

Replace manual endpoint typing in the dashboard with an automatically populated
dropdown containing every MuMuPlayer endpoint that is online and verified
through ADB. The user selects an endpoint and connects without entering an IP
address or port.

## Scope

This change covers device discovery and selection in the existing one-emulator
dashboard foundation. It prepares a clean selection interface for later
multi-emulator support, but it does not run multiple automation workers.

The application will:

- scan once automatically when the dashboard opens;
- provide a **Quét lại** button for an explicit rescan;
- show only verified online MuMu endpoints;
- allow the user to select one endpoint from a dropdown;
- connect to exactly the selected endpoint;
- remember the selected endpoint between launches.

The application will not:

- show offline endpoints;
- show unrelated phones or other emulators;
- continuously poll ADB in the background;
- add tap, swipe, package-launch, battle, or upgrade operations;
- add a generic ADB shell or exec-out API.

## User Interface

The existing free-text manual endpoint field is replaced by:

1. a device dropdown;
2. a **Quét lại** button;
3. the existing **Kết nối** button.

Dropdown entries use the endpoint format returned by ADB:

```text
127.0.0.1:7555
127.0.0.1:16384
```

The selected endpoint is stored in the existing
`AppConfig.manual_adb_endpoint` field for schema compatibility. In this
feature, that field represents the user's preferred endpoint; it is no longer
edited as free text in the dashboard.

## Discovery and Verification

`MuMuAdapter` remains the single authority for MuMu evidence and ADB probing.
It will expose an operation that returns all verified online MuMu candidates,
not merely one selected candidate.

An endpoint is eligible for the dropdown only when:

- it is backed by a MuMu/Nemu process listener;
- the typed ADB connection/list operation confirms the exact endpoint in
  `state=device`;
- it is deduplicated by endpoint string.

Non-ADB MuMu listener ports, offline transports, generic phones, and unrelated
emulators are excluded.

The persisted preferred endpoint is only a selection-order hint among endpoints
that independently pass process-backed MuMu verification. A legacy or
user-edited configuration value never grants device trust by itself.

The existing evidence-based selector remains available for diagnostics. The
dashboard does not ask the selector to guess: it connects the exact
`DeviceCandidate` chosen in the dropdown.

## Asynchronous Scan Flow

ADB probing may take long enough to make Tk unresponsive, so scans do not run
on the Tk event thread.

1. `AutoCOCApp` starts a scan after the initial widgets are built.
2. The UI enters the scanning state and disables the dropdown, **Quét lại**,
   and **Kết nối**.
3. A single background scan calls the ViewModel discovery operation.
4. The result or error is handed back to the Tk thread.
5. The Tk thread updates widgets only if the application is still open and the
   result belongs to the latest scan generation.
6. Controls are re-enabled according to whether any verified device exists.

Only one scan is active at a time. Closing the application invalidates pending
results and prevents callbacks from updating destroyed widgets.

## Selection Rules

After every successful scan:

1. preserve the currently selected endpoint if it remains in the result;
2. otherwise select the persisted preferred endpoint if it is present in the
   process-verified online result;
3. otherwise select the first verified endpoint in deterministic order;
4. if the result is empty, clear the selection and disable **Kết nối**.

Changing the dropdown selection persists the endpoint atomically through
`ConfigStore`.

Pressing **Kết nối** resolves the selected endpoint back to the corresponding
`DeviceCandidate`. It must never silently substitute another endpoint.

## States and Error Handling

### Scanning

- Dropdown text: **Đang quét…**
- Dropdown disabled
- **Quét lại** disabled
- **Kết nối** disabled

### Devices Found

- Dropdown contains every verified online endpoint
- One endpoint is selected according to the selection rules
- **Quét lại** enabled
- **Kết nối** enabled

### No Devices Found

- Dropdown text: **Không tìm thấy MuMu online**
- Dropdown disabled
- **Quét lại** enabled
- **Kết nối** disabled

### Scan Error

- The failure is displayed in Vietnamese without terminating the application.
- The dropdown contains no stale selectable devices.
- **Quét lại** remains enabled.
- **Kết nối** remains disabled.

If a device goes offline, it is removed by the next rescan. A connection error
does not cause the dashboard to connect to a different endpoint.

## Component Changes

### `autococ.emulators.mumu`

- Produce all verified online MuMu `DeviceCandidate` values.
- Preserve typed read-only ADB probing and deterministic deduplication.

### `autococ.ui.view_model`

- Expose verified-device refresh results.
- Persist the preferred selected endpoint atomically.
- Resolve a selected endpoint to the exact current candidate.

### `autococ.ui.app`

- Replace free-text endpoint entry with a dropdown.
- Add **Quét lại**.
- Start the first scan automatically.
- Run scanning off the Tk thread and marshal results to Tk safely.
- Enforce the scanning/found/empty/error control states.

## Testing

Automated tests will verify:

- only verified online MuMu endpoints appear;
- multiple endpoints are returned in deterministic order without duplicates;
- offline, generic, and non-ADB endpoints are excluded;
- the current selection is preserved while online;
- the persisted endpoint is preferred when available;
- the first endpoint is selected when no preference is available;
- a missing previous selection falls back to the first verified endpoint;
- **Kết nối** uses the exact selected candidate;
- empty and error states disable connection;
- a scan cannot update UI state after application teardown;
- repeated scan requests do not create overlapping active scans.

The full repository gate remains:

- all Pytest tests pass;
- statement coverage remains at least 85%;
- Ruff passes over `src`, `tests`, and `scripts`;
- strict mypy passes over `src`;
- the worktree is clean after commit.
