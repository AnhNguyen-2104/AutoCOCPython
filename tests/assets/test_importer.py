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

    assert (destination / ".autococ-managed-assets.json").is_file()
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
    } == {
        ".autococ-managed-assets.json",
        "manifest.json",
        "templates/current.png",
    }


def test_importer_rejects_unmanaged_populated_destination_without_mutating_it(
    tmp_path: Path,
) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "personal-files"
    (source / "templates").mkdir(parents=True)
    (source / "templates" / "approved.png").write_bytes(b"approved")
    (destination / "nested").mkdir(parents=True)
    (destination / "keep.txt").write_bytes(b"keep")
    (destination / "nested" / "photo.png").write_bytes(b"personal")
    before = {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError, match="AutoCOC-managed"):
        AssetImporter().import_from(source, destination)

    after = {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_importer_rejects_invalid_managed_marker_without_mutating_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "unmanaged"
    (source / "templates").mkdir(parents=True)
    destination.mkdir()
    (destination / ".autococ-managed-assets.json").write_text(
        '{"format": "not-autococ"}\n', encoding="utf-8"
    )
    (destination / "keep.txt").write_bytes(b"keep")

    with pytest.raises(ValueError, match="AutoCOC-managed"):
        AssetImporter().import_from(source, destination)

    assert (destination / "keep.txt").read_bytes() == b"keep"
    assert (destination / ".autococ-managed-assets.json").read_text(
        encoding="utf-8"
    ) == '{"format": "not-autococ"}\n'


def test_importer_narrowly_adopts_an_exact_legacy_manifest_tree(tmp_path: Path) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "legacy-assets"
    templates = source / "templates"
    templates.mkdir(parents=True)
    old_template = templates / "old.png"
    old_template.write_bytes(b"old")
    AssetImporter().import_from(source, destination)
    marker = destination / ".autococ-managed-assets.json"
    if marker.exists():
        marker.unlink()

    old_template.unlink()
    (templates / "new.png").write_bytes(b"new")
    AssetImporter().import_from(source, destination)

    assert marker.is_file()
    assert not (destination / "templates" / "old.png").exists()
    assert (destination / "templates" / "new.png").read_bytes() == b"new"


def test_importer_rejects_a_manifest_shaped_but_unverified_legacy_tree(
    tmp_path: Path,
) -> None:
    source = tmp_path / "reference"
    destination = tmp_path / "personal-files"
    (source / "templates").mkdir(parents=True)
    destination.mkdir()
    (destination / "manifest.json").write_text(
        '{"source": "elsewhere", "files": []}\n', encoding="utf-8"
    )
    (destination / "keep.txt").write_bytes(b"keep")

    with pytest.raises(ValueError, match="AutoCOC-managed"):
        AssetImporter().import_from(source, destination)

    assert (destination / "keep.txt").read_bytes() == b"keep"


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
