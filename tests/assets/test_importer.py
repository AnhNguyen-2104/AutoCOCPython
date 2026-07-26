import hashlib
from pathlib import Path

from autococ.assets.importer import AssetImporter


def test_importer_copies_only_approved_assets(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "output"
    (source / "templates" / "models").mkdir(parents=True)
    (source / "templates" / "attack.png").write_bytes(b"png")
    (source / "templates" / "license.py").write_bytes(b"forbidden")
    (source / "templates" / "models" / "smart_farm.onnx").write_bytes(b"onnx")
    (source / "templates" / "models" / "engine.pyd").write_bytes(b"forbidden")
    (source / "templates" / "models" / "engine.so").write_bytes(b"forbidden")
    defaults = source / "bin" / "bin" / "user_configs" / "default"
    defaults.mkdir(parents=True)
    (defaults / "config.json").write_text("{}", encoding="utf-8")
    (source / "bin" / "core_engine.pyd").write_bytes(b"forbidden")
    (source / "manager.exe").write_bytes(b"forbidden")

    manifest = AssetImporter().import_from(source, destination)

    copied = {record.relative_path for record in manifest.files}
    assert copied == {
        "defaults/config.json",
        "models/smart_farm.onnx",
        "templates/attack.png",
    }
    assert [record.relative_path for record in manifest.files] == sorted(copied)
    attack = next(
        record for record in manifest.files if record.relative_path == "templates/attack.png"
    )
    assert attack.sha256 == hashlib.sha256(b"png").hexdigest()
    assert attack.size == 3
    assert not (destination / "bin" / "core_engine.pyd").exists()
    assert not (destination / "manager.exe").exists()
    assert not (destination / "models" / "engine.pyd").exists()
    assert not (destination / "models" / "engine.so").exists()
    assert not (destination / "templates" / "license.py").exists()
