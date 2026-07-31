# Task 1 Report: Main Village Battle Transition Deployment

## Scope

Implemented the deployment precondition change in `MainVillageDevicePort.deploy()` so a fresh, trusted deployment frame may be either `MainScene.OPPONENT` or `MainScene.BATTLE`. Resource acceptance remains unchanged: it is still based on the preceding trusted `OPPONENT` observation.

No live ADB input, MuMu interaction, sleeps, retries, Back actions, fixed-coordinate actions, gem actions, engine changes, or unrelated refactors were performed.

## Root Cause

After a trusted opponent with readable resources is accepted, automatic game transition can advance to `BATTLE` before `deploy()` captures its fresh frame. The former exact `OPPONENT` requirement rejected this otherwise trusted, valid deployment state before loading or executing the validated program.

## TDD Evidence

### RED

Added the required trusted-`BATTLE` port regression and low-confidence `BATTLE` zero-input regression, and changed the offline replay's deployment observation from `OPPONENT` to `BATTLE`. Before production code was changed, ran:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\main_village\test_port.py::test_active_battle_loads_explicit_direction_and_executes_validated_program `
  tests\main_village\test_port.py::test_low_confidence_active_battle_causes_zero_deployment_input `
  tests\integration\test_main_village_offline.py::test_offline_runtime_confirms_army_before_replaying_main_village_battle `
  -q
```

Result: exit `1`; `2 failed, 1 passed`.

- Trusted `BATTLE` failed with `SafetyStop: Expected confirmed opponent scene` at the prior exact-scene gate.
- Low-confidence `BATTLE` was blocked, but its assertion failed because the prior diagnostic did not name the allowed `opponent or battle` transition.
- The offline replay passed and retained its expected tap sequence.

### GREEN

Replaced only the deployment precondition with the existing `_is_trusted(...)` gate plus a local `OPPONENT`/`BATTLE` allowed-scene check. `_require_scene()` was not changed, so navigation actions still require their exact trusted scene.

Ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_port.py tests\integration\test_main_village_offline.py -q
```

Result: exit `0`; `36 passed in 0.45s`.

## Changed Files

- `src/autococ/main_village/port.py`
- `tests/main_village/test_port.py`
- `tests/integration/test_main_village_offline.py`

## Safety Review

- Deployment proceeds only from trusted `OPPONENT` or trusted `BATTLE` observations.
- Low-confidence `BATTLE` stops before decoding, catalog loading, executor invocation, or device input; its test asserts zero taps, zero Back actions, zero catalog calls, and zero executor calls.
- Existing trusted `OPPONENT` deployment remains covered by its existing test.
- The offline replay preserves the fresh deployment screenshot and expected tap sequence.
- Other scenes and low-confidence frames retain fail-closed behavior through the new local guard; no deployment input is produced.

## Full Verification

```text
pytest -q: 414 passed, 1 skipped in 62.81s
  (the only skip is the existing Windows symlink-permission test)
ruff check src tests scripts: All checks passed
mypy --strict src: Success: no issues found in 41 source files
uv lock --check: exit 0
uv build --wheel: exit 0; wheel built successfully
git diff --check: exit 0
```

## Independent Review

An independent diff review found no critical, important, or minor issues. It confirmed the diff matches the brief and preserves the trusted-scene safety gate.

## Replay Coverage Correction

The legacy direct pre-countdown replay, `test_offline_runtime_replays_skip_accept_deploy_battle_and_return_home`, was restored to a deployment-time `OPPONENT` observation. The Army-confirmed replay, `test_offline_runtime_confirms_army_before_replaying_main_village_battle`, now consumes a trusted `BATTLE` observation immediately after its readable accepted `OPPONENT`, while preserving the following `BATTLE` observation and the expected tap sequence.

Ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\integration\test_main_village_offline.py::test_offline_runtime_replays_skip_accept_deploy_battle_and_return_home tests\integration\test_main_village_offline.py::test_offline_runtime_confirms_army_before_replaying_main_village_battle -q
```

Result: exit `0`; `2 passed in 0.56s`.

Ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_port.py tests\integration\test_main_village_offline.py -q
```

Result: exit `0`; `36 passed in 0.45s`.

## Trusted Home Deployment Stop Coverage

Added `test_trusted_home_causes_zero_deployment_input` to verify a trusted, above-threshold `HOME` observation is rejected by `deploy()` with the `opponent or battle` diagnostic before any input or deployment work. The regression asserts zero taps, zero Back actions, zero builtin/custom catalog calls, and zero executor calls.

Ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_port.py::test_trusted_home_causes_zero_deployment_input -q
```

Result: exit `0`; `1 passed in 0.31s`.

Ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_port.py tests\integration\test_main_village_offline.py -q
```

Result: exit `0`; `37 passed in 0.36s`.

## Commit

`a2aedc722d35f696f6d14cf258c2bedb81551678` — `fix: deploy after main battle transition`.

## Concerns

`git diff --check` exited successfully but emitted the repository's existing LF-to-CRLF working-copy warnings. No whitespace error was reported.
