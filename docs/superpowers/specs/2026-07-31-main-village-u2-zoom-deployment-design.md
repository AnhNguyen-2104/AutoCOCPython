# Main Village uiautomator2 Zoom and Deployment Design

## Goal

Make Main Village deployment reliable on the selected MuMuPlayer by reproducing the
sample tool's `zoom_out_python` behavior with direct Python `uiautomator2` calls, then
deploying in the required order: troops, siege, heroes, and spells.

## Evidence and root cause

The sample tool's compiled `lib_utils.pyd` exposes `zoom_out_python(percent, steps)` and
contains calls to `uiautomator2.connect` and `pinch_in`. Its compiled defaults indicate an
80 percent pinch over 10 steps. It caches the u2 connection, refreshes an old agent, logs
timings, and handles connection and security errors. The `.pyd` cannot be imported safely
from this project because it depends on the sample tool's bundled CPython/Nuitka runtime;
an isolated import exits with a native failure.

The current Python engine does not zoom before deployment. Its built-in points are close
to the red deployment boundary, and `DeploymentExecutor` sends consecutive taps without
an inter-input delay. Screenshots show troop counts remaining on the battle bar after the
sequence, consistent with taps landing in an invalid deployment area.

## Reuse boundary

The implementation will reuse the sample tool's observable behavior rather than its
native binary:

- Add `uiautomator2>=3.5,<4` and call `pinch_in(percent=80, steps=10)` on the selected
  MuMu ADB serial.
- Retain the project's copied templates, coordinate profiles, models, and combo data.
- Reproduce connection caching, bounded reconnect, timing logs, and fail-closed errors.
- Do not load `lib_utils.pyd`, `custom_deploy.pyd`, or `core_engine.pyd` at runtime.
- Do not control zoom with the Windows mouse or MuMu window coordinates.

## Components

### uiautomator2 gesture adapter

A focused adapter under `autococ.adb` will own u2 connections by ADB serial. Its public
operation is a bounded `pinch_in(serial, percent=80, steps=10)` call. A connection may be
reused for at most 30 minutes. An expired or failed connection is discarded and connected
again once; a second failure is reported without falling back to mouse input.

`DeviceSession` will expose the gesture through the same cancellation and input-authority
lease used by tap and swipe. Stop, pause, and session revocation therefore prevent a new
zoom gesture from being dispatched.

### Main Village deployment preparation

After an opponent passes resource thresholds, `MainVillageDevicePort.deploy` will:

1. Confirm the current scene is a trusted opponent or battle scene.
2. Perform two bounded 80 percent, 10-step pinch-in gestures on the connected serial.
3. Wait 350 ms between gestures and 1 second after the final gesture so the camera settles.
4. Capture a new PNG after zoom; the pre-zoom frame must never be used for deployment.
5. Re-run scene recognition and require a trusted opponent or battle scene.
6. Load and execute the deployment program using the post-zoom frame dimensions.

If zoom, recapture, decoding, or scene confirmation fails, deployment stops with a clear
error and sends no troop-bar or map taps.

### Coordinates and order

Built-in programs will use explicit role ordering instead of JSON key order:

1. All troop roles, including balloons and Electro Dragons.
2. The selected siege machine.
3. Every detected available hero.
4. Spells in their existing profile order.

Before scaling to the device frame, built-in troop, siege, and hero deployment points will
be shifted 24 reference pixels outward from the base according to direction: top-left
`(-24, -24)`, top-right `(+24, -24)`, bottom-left `(-24, +24)`, and bottom-right
`(+24, +24)`. Spell targets remain unchanged because they belong inside the base. Points
remain bounded to the 1600x900 reference viewport. Custom `@custom` points are not modified.

The executor will wait 120 ms between every selected-icon tap and map tap. Existing
cancellation checkpoints, gem exclusions, bottom-bar-only icon search, and fail-closed
template validation remain active.

## Logging and errors

The application log and file journal will receive concise Vietnamese events for connecting
u2, zoom attempts, post-zoom scene confirmation, the start of each deployment category,
and failures. Errors must include the selected MuMu serial and stage, but no secrets or
native trace dumps.

## Tests and acceptance criteria

Automated tests will use injected fake u2 devices; the test suite will not require a live
emulator. Tests must prove:

- The exact serial, 80 percent, and 10 steps are used.
- Connections are reused, expire after 30 minutes, and reconnect only once after failure.
- Cancellation or revoked input authority blocks a gesture.
- Deployment always recaptures after zoom and rejects an untrusted post-zoom scene.
- Built-in order is troops, siege, heroes, spells independent of JSON key order.
- Directional offsets are correct, bounded, and never alter spell or custom points.
- The executor waits 120 ms between consecutive input events.
- Existing Main Village, Builder Base, device discovery, pause, stop, lint, type, and full
  test suites continue to pass.

Live acceptance on the current 1600x900 MuMu instance requires logs to show zoom completion
before deployment, visible troops/siege/heroes leaving the battle bar, and no taps rejected
at the map boundary for the selected top-left profile.
