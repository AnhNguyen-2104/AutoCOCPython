# AutoCOC Python

Python 3.12 desktop automation for one verified MuMuPlayer Clash of Clans
session. This is a clean implementation: it does not load the compiled
modules, license system, updater, or executables from the reference
distribution.

## Automation safety boundary

Main Village is deliberately fail-closed: inputs require a verified MuMuPlayer connection, a confirmed
screen scene and matched center, readable loot that reaches every configured
threshold, and a valid deployment program with safe in-frame coordinates.
There are no fallback taps and the runtime must not select a gem action.

Live input is disabled by default. Main Village becomes usable only after the
operator has connected through the verified device dropdown and explicitly
checked **Cho phép thao tác trực tiếp (cho phép chạm/vuốt)**. Disconnecting or
losing verification revokes that permission. Start snapshots the configuration;
Pause, Resume, and Stop operate through the dashboard controls.
Main Village defaults to continuous farming. For the required first validation
run, check **Chỉ chạy 1 trận rồi dừng** before pressing Start. Uncheck it only
after that one-battle gate succeeds.

Builder Base runtime is available behind the same explicit live-input arm, but
it is only replay-verified offline; a live Builder Base battle has not been
validated. Its required one-battle gate keeps **Số trận mỗi lần chạy = 1** and
allows `0` only after that gate succeeds. Follow
[docs/builder-base-operator-checklist.md](docs/builder-base-operator-checklist.md)
before arming input. Builder vision accepts only an exact `1600x900` decoded
frame and otherwise fails closed before input. Its ability delay and maximum-use
budget apply once to the whole battle, including an optional second stage.
Builder wall execution and Clan Games are not implemented. There is no Smart
mode or automatic village switching. Wall settings visible in the dashboard are
stored configuration only; they do not trigger upgrade actions.

Read the required live-validation procedure before arming input:
[docs/main-village-operator-checklist.md](docs/main-village-operator-checklist.md).

## Development

```powershell
uv venv --python 3.12 .venv
uv sync --locked --extra dev
.\.venv\Scripts\python.exe scripts/import_reference_assets.py `
  --source D:\COC\AutoCOCVN `
  --destination assets
.\.venv\Scripts\python.exe -m autococ
```

When the dashboard opens, it scans online, process-verified MuMuPlayer
endpoints. Choose one in **Thiết bị MuMuPlayer** and press **Kết nối**.
Offline endpoints and unrelated ADB devices are not shown.

Run a read-only connection and screenshot diagnostic:

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose
```

`--diagnose` connects to a verified candidate, captures a screenshot, runs
Builder vision, and prints the detected scene, confidence, required matched
center, and confirmation result. It exits nonzero unless the required Builder
scene is confirmed. The command is read-only: it never taps, swipes, sends a
key/Back action, launches Clash of Clans, or saves configuration.

Wheel builds include the required Builder templates, attack digit templates,
and `deploy_zone.onnx`; startup fails closed if that packaged asset set is
unavailable.
