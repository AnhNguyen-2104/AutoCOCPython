# AutoCOC Python

Python 3.12 desktop automation foundation for MuMuPlayer.

The project is a clean implementation. It does not load the compiled modules,
license system, updater, or executables from the reference distribution.

## Development

```powershell
uv venv --python 3.12 .venv
uv sync --locked --extra dev
.\.venv\Scripts\python.exe scripts/import_reference_assets.py `
  --source D:\COC\AutoCOCVN `
  --destination assets
.\.venv\Scripts\python.exe -m autococ
```

When the dashboard opens, it scans for every MuMuPlayer endpoint that is online
and verified through ADB. Choose an endpoint from **Thiết bị MuMuPlayer** and
press **Kết nối**. Use **Quét lại** after starting or stopping a MuMu instance.
Offline endpoints and unrelated ADB devices are not shown.

Run a read-only connection and screenshot diagnostic:

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose
```

This milestone is the dashboard and read-only MuMuPlayer foundation, not the
finished battle engine. It does not perform taps, swipes, package launches,
battles, or upgrades.
