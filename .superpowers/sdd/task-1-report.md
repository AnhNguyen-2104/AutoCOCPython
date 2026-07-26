# Task 1 Report: Typed ADB Input and Landscape Frame Geometry

## Scope

Implemented Task 1 only in the requested worktree. No tap, swipe, Back, or
package-launch command was sent to a real MuMu endpoint: all runner tests use
an injected recording executor and all session tests use `FakeRunner`.

## RED/GREEN evidence

### Runner vectors

RED command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py -v
```

Observed result: `1 failed, 7 passed`; the new test failed with
`AttributeError: 'AdbRunner' object has no attribute 'tap'`.

GREEN command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py -v
```

Observed result: `8 passed`.

### Session safety and cancellation

RED command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_session.py tests\test_controller.py -v
```

Observed result: `10 failed, 14 passed`; failures were the missing
`DeviceSession.frame_size`, typed session input methods, and
`CancellationToken.wait` interfaces.

GREEN command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_session.py tests\test_controller.py -v
```

Observed result: `24 passed`.

Additional focused RED/GREEN cycles covered the previously untested safety
requirements:

- Swipe endpoint bounds: RED was `Failed: DID NOT RAISE ValueError`; GREEN was
  `1 passed` after validating the end point.
- Cached frame geometry: RED raised `RuntimeError: ADB screencap did not
  return PNG data` after a successful frame was cached; GREEN was `1 passed`
  after input validation used the latest successful decoded frame size.

## Implementation

- Added fixed-vector `AdbRunner` methods for tap, swipe, Android Back, and
  Clash of Clans launch.
- Added Pillow-decoded, cached `DeviceSession.frame_size()` geometry and typed
  cancellation-aware session input methods.
- Session input validates all coordinates and swipe duration (`50..2000` ms)
  before its checkpoint and runner call.
- Added interruptible `CancellationToken.wait()` using a monotonic deadline,
  checkpoints, and waits no longer than 0.1 seconds.

## Final verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py tests\adb\test_session.py tests\test_controller.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git diff --check
```

Observed result: `34 passed in 0.43s`; Ruff reported `All checks passed!`;
mypy reported `Success: no issues found in 22 source files`; `git diff --check`
exited 0 (only non-fatal CRLF conversion warnings were emitted by Git).

## Changed files

- `src/autococ/adb/runner.py`
- `src/autococ/adb/session.py`
- `src/autococ/controller.py`
- `tests/adb/test_runner.py`
- `tests/adb/test_session.py`
- `tests/test_controller.py`
- `.superpowers/sdd/task-1-report.md`

`src/autococ/adb/__init__.py` required no change because all its existing
exports remain correct; no newly public package symbol was introduced.

## Self-review

Confirmed the literal runner command vectors match the task exactly; no
generic `shell`/`exec_out` method was added. Every session input delegates to
the typed runner only after validation and a final cancellation checkpoint.
PNG dimensions, rather than `wm size`, provide input bounds. Tests cover
pre-cancellation, bounds, duration, checkpoint ordering, caching, and
interruptible waits.

## Commit and concerns

Implementation commit: `d7b9a6900b3502077021d205b10f4fb2cb167430`
(`feat: add cancellation-safe typed adb input`).
There are no concerns or out-of-scope changes.

## Critical safety regression fix

Review identified that `Image.open(...).size` accepts a PNG containing a valid
signature, IHDR, and IDAT header without the image data. The session then
cached unverified dimensions and could allow a tap from that cache.

RED command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_session.py::test_truncated_png_with_valid_signature_and_ihdr_cannot_enable_input -v
```

Observed result: `1 failed`; the expected `RuntimeError` was not raised for a
41-byte signature-valid, IHDR-valid PNG prefix. This reproduced the reported
cache-and-input safety defect.

GREEN command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_session.py::test_truncated_png_with_valid_signature_and_ihdr_cannot_enable_input -v
```

Observed result: `1 passed`. `frame_size()` now verifies the PNG, reopens it,
and fully loads it before caching dimensions. The regression test also proves
that a subsequent `tap` raises and produces zero fake-runner input calls.

Verification command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\adb\test_runner.py tests\adb\test_session.py tests\test_controller.py -v
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
git diff --check
```

Observed result: `35 passed in 0.64s`; Ruff and mypy both exited 0; `git diff
--check` exited 0 (with only Git CRLF conversion warnings).

Safety-fix implementation commit:
`c059aff5ac917757b6df89226b6e4df800f9177e`
(`fix: reject truncated screenshot frames`). No live device input was sent.
