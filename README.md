# AutoCOC Python

Python 3.12 desktop automation foundation for MuMuPlayer.

The project is a clean implementation. It does not load the compiled modules,
license system, updater, or executables from the reference distribution.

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

This milestone is the dashboard and read-only MuMuPlayer foundation, not the
finished battle engine. It does not perform taps, swipes, package launches,
battles, or upgrades.
