# Bot Activity Log Design

## Goal

Show a chronological, human-readable bot activity log inside the application
and persist the same activity to daily UTF-8 files. When the bot finds an
opponent but does not deploy, the log must identify the exact stage and safety
reason instead of showing only a short terminal error in the header.

## Existing Context

Workers already publish immutable `BotEvent` objects through `EventBus`. The UI
drains at most 25 events every 250 milliseconds, but currently selects only one
event for the `Bot:` header and discards the rest after state handling. Event
timestamps and structured `details` already exist, so the new log will reuse
that stream rather than introduce a second source of truth.

The deployment port currently wraps executor failures in a generic
`Validated deployment could not be executed` safety stop. That hides useful
causes such as a missing troop icon, an unsafe deployment point, or an invalid
combo. The activity log requires the safe underlying message to remain visible.

## Chosen Architecture

### Activity formatter and daily journal

Add a focused activity-log module that:

- accepts drained `BotEvent` instances in chronological order;
- converts stable engine phases and controller messages into Vietnamese;
- produces one complete display line per event;
- writes the same full line to a daily file;
- never truncates file or panel messages;
- catches file-system errors so a logging failure cannot stop automation.

Daily files live under:

```text
D:\COC\AutoCOCPython\logs\autococ-YYYY-MM-DD.log
```

The path is based on the application base directory and the event's local
calendar date. Files use UTF-8 and append-only writes. Retention keeps the
current date plus the previous six calendar dates. Cleanup only considers
regular files matching `autococ-YYYY-MM-DD.log`; it never follows symlinks or
deletes unrelated files.

The `logs/` directory is ignored by Git.

### UI monitor panel

The existing `Giám sát` panel becomes a vertical split:

1. current MuMu screenshot and capture button;
2. `Nhật ký hoạt động` read-only text box beneath it.

The panel:

- appends every event drained in a UI tick, not only the event selected for the
  header;
- automatically scrolls to the newest entry;
- retains the newest 500 display lines in a bounded `deque`;
- survives mode-page rerenders by repopulating the text box from that deque;
- provides `Xóa hiển thị`, which clears only the in-memory/UI history;
- provides `Mở thư mục log`, which opens the existing `logs` directory on
  Windows and reports failures without stopping the bot.

The existing `Bot:` header behavior, error precedence, 40-character truncation,
and runtime control state transitions remain unchanged.

### Diagnostic enrichment

Main Village events gain enough structured detail to explain the decision:

- accepted and skipped opponents record readable gold, elixir, dark elixir,
  configured minimums, resource confidence, and skip count where applicable;
- `deployment_started` records the selected combo and deployment direction;
- the deployment port preserves the executor's safe cause in its
  `SafetyStop`, for example:
  `Không thể thả quân: Missing or low-confidence deployment icon: dragon.png`;
- scene mismatch, timeout, unreadable-resource, cancellation, and connection
  errors retain their existing fail-closed behavior and appear untruncated in
  the panel/file.

The formatter uses explicit mappings for known phases and a readable fallback
for unknown future events. It must not change event state or `details`.

Example:

```text
[12:41:02] INFO  Đã tìm thấy đối thủ: Vàng 1.573.444/500.000; Dầu 1.245.197/500.000; Dầu đen 20.329/100
[12:41:02] INFO  Đối thủ đạt ngưỡng, chuẩn bị thả quân
[12:41:03] INFO  Kiểm tra thả quân: combo electro_dragon, hướng top_left
[12:41:03] ERROR Không thể thả quân: không nhận diện được biểu tượng dragon.png
```

## Error Handling

- A file-write or retention-cleanup error adds one visible journal warning and
  leaves bot state/control behavior unchanged.
- Repeated identical file errors are suppressed until a later write succeeds,
  preventing a 250-millisecond UI error loop.
- UI insertion failures during shutdown are ignored only after the app has
  entered its existing closed state.
- No screenshots, credentials, ADB command output, or gems are written to log
  files.

## Alternatives Rejected

### Write directly from every engine and controller

This duplicates formatting and file logic across worker threads and creates a
second activity stream that can disagree with the UI.

### Use only Python's global logging calls

It produces robust files but does not naturally preserve the existing
`BotEvent` ordering and UI state semantics. Bridging it back to the UI would
add another queue without improving the user-facing result.

### Log only inside the UI

This is the smallest change, but provides no persistent artifact for diagnosing
the next failed deployment.

## Test Strategy

1. Formatter tests cover known phases, Vietnamese resource summaries,
   untruncated errors, local timestamps, structured details, and unknown-event
   fallback without mutating events.
2. Journal tests cover UTF-8 daily append, seven-date retention, unrelated-file
   preservation, symlink rejection, and non-fatal de-duplicated write errors.
3. UI tests prove every drained event is appended in order, history is capped
   at 500 lines, rerenders restore history, clear affects only display history,
   and existing header/error/control semantics are unchanged.
4. Main Village engine tests verify accepted/skipped resource details and
   deployment combo/direction details.
5. Deployment tests verify the executor's specific safe cause reaches the
   terminal `BotEvent` while producing no extra device input.
6. All tests use fakes and temporary directories. No live ADB input or MuMu
   interaction occurs during implementation, review, or verification.

## Scope Boundaries

- Do not implement wall upgrades or Clan Games.
- Do not alter scene thresholds, matching, resource policy, deployment
  coordinates, cancellation semantics, or device authorization.
- Do not store screenshots or sensitive emulator data in the log.
- Do not add external dependencies; use the Python standard library and
  existing CustomTkinter components.
