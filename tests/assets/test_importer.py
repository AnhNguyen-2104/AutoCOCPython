import hashlib
from pathlib import Path

import pytest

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


def test_importer_replaces_destination_with_exact_manifest_projection(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "output"
    templates = source / "templates"
    templates.mkdir(parents=True)
    obsolete = templates / "obsolete.png"
    obsolete.write_bytes(b"obsolete")

    AssetImporter().import_from(source, destination)

    obsolete.unlink()
    (templates / "current.png").write_bytes(b"current")
    (destination / "templates" / "stale.png").write_bytes(b"stale")
    (destination / "models").mkdir(exist_ok=True)
    (destination / "models" / "engine.exe").write_bytes(b"forbidden")

    manifest = AssetImporter().import_from(source, destination)

    assert {record.relative_path for record in manifest.files} == {"templates/current.png"}
    assert {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    } == {"manifest.json", "templates/current.png"}


def test_importer_rejects_destination_that_overlaps_source(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    (source / "templates").mkdir(parents=True)

    with pytest.raises(ValueError, match="overlap"):
        AssetImporter().import_from(source, source)

    with pytest.raises(ValueError, match="overlap"):
        AssetImporter().import_from(source, tmp_path)


def test_importer_rejects_symlinked_asset_outside_source(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "output"
    templates = source / "templates"
    templates.mkdir(parents=True)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    linked = templates / "linked.png"
    try:
        linked.symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks is not permitted in this environment")

    manifest = AssetImporter().import_from(source, destination)

    assert not manifest.files
    assert not (destination / "templates" / "linked.png").exists()
