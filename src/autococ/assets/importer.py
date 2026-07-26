import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any


@dataclass(frozen=True, slots=True)
class AssetRecord:
    relative_path: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class AssetManifest:
    source: str
    files: tuple[AssetRecord, ...]


class AssetImporter:
    default_names = {"config.json", "coords.json", "clan_games.json"}
    model_suffixes = {".onnx"}
    template_suffixes = {".ico", ".png"}
    marker_name = ".autococ-managed-assets.json"
    marker_bytes = (
        b'{"format":"autococ-managed-asset-tree","schema_version":1,'
        b'"sentinel":"a72f914d-2f30-43cd-a2cf-7caef61f5891"}\n'
    )

    def import_from(self, source: Path, destination: Path) -> AssetManifest:
        source_root = source.resolve()
        destination_root = destination.resolve()
        self._validate_paths(source_root, destination, destination_root)
        destination_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{destination_root.name}.staging-", dir=destination_root.parent
            )
        )
        try:
            manifest = self._build_manifest(source_root, staging)
            self._replace_destination(staging, destination_root)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return manifest

    def _build_manifest(self, source: Path, destination: Path) -> AssetManifest:
        records: list[AssetRecord] = []
        template_root = source / "templates"
        if template_root.exists():
            for path in sorted(template_root.rglob("*")):
                if not self._is_source_file(path, source):
                    continue
                relative = path.relative_to(template_root)
                if relative.parts[0] == "models":
                    if path.suffix.lower() not in self.model_suffixes:
                        continue
                    target_relative = Path("models") / Path(*relative.parts[1:])
                else:
                    if path.suffix.lower() not in self.template_suffixes:
                        continue
                    target_relative = Path("templates") / relative
                records.append(self._copy(path, destination / target_relative, target_relative))

        defaults_root = source / "bin" / "bin" / "user_configs" / "default"
        for name in sorted(self.default_names):
            path = defaults_root / name
            if self._is_source_file(path, source):
                relative = Path("defaults") / name
                records.append(self._copy(path, destination / relative, relative))

        custom_combos = source / "bin" / "bin" / "user_configs" / "custom_combos.json"
        if self._is_source_file(custom_combos, source):
            relative = Path("defaults") / "custom_combos.json"
            records.append(self._copy(custom_combos, destination / relative, relative))

        manifest = AssetManifest(
            str(source.resolve()),
            tuple(sorted(records, key=lambda record: record.relative_path)),
        )
        manifest_path = destination / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "source": manifest.source,
                    "files": [asdict(record) for record in manifest.files],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (destination / self.marker_name).write_bytes(self.marker_bytes)
        return manifest

    def _validate_paths(self, source: Path, destination: Path, resolved_destination: Path) -> None:
        if not source.is_dir():
            raise ValueError("source must be an existing directory")
        if destination.is_symlink():
            raise ValueError("destination must not be a symlink")
        if resolved_destination == resolved_destination.parent:
            raise ValueError("destination must not be a filesystem root")
        if (
            resolved_destination.is_relative_to(source)
            or source.is_relative_to(resolved_destination)
        ):
            raise ValueError("destination must not overlap source")
        if destination.exists() and not destination.is_dir():
            raise ValueError("destination must be a directory")
        if destination.exists():
            self._validate_existing_destination(source, destination)

    def _validate_existing_destination(self, source: Path, destination: Path) -> None:
        if next(destination.iterdir(), None) is None:
            return
        marker = destination / self.marker_name
        if marker.is_file() and not marker.is_symlink():
            if marker.read_bytes() == self.marker_bytes:
                return
        elif not marker.exists() and self._is_valid_legacy_tree(source, destination):
            return
        raise ValueError(
            "destination is populated but is not a verified AutoCOC-managed asset tree; "
            "choose an empty destination or remove its contents yourself"
        )

    def _is_valid_legacy_tree(self, source: Path, destination: Path) -> bool:
        manifest_path = destination / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return False
        try:
            payload: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict) or set(payload) != {"source", "files"}:
            return False
        manifest_source = payload["source"]
        files = payload["files"]
        if (
            not isinstance(manifest_source, str)
            or not isinstance(files, list)
            or Path(manifest_source).resolve() != source
        ):
            return False

        expected_files = {"manifest.json"}
        seen: set[str] = set()
        for record in files:
            if not self._valid_legacy_record(record, seen):
                return False
            relative_path = record["relative_path"]
            relative = PurePosixPath(relative_path)
            target = destination.joinpath(*relative.parts)
            if target.is_symlink() or not target.is_file():
                return False
            try:
                data = target.read_bytes()
            except OSError:
                return False
            if len(data) != record["size"]:
                return False
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                return False
            expected_files.add(relative_path)

        actual_files: set[str] = set()
        for path in destination.rglob("*"):
            if path.is_symlink():
                return False
            if path.is_file():
                actual_files.add(path.relative_to(destination).as_posix())
        return actual_files == expected_files

    def _valid_legacy_record(self, record: object, seen: set[str]) -> bool:
        if not isinstance(record, dict) or set(record) != {
            "relative_path",
            "sha256",
            "size",
        }:
            return False
        relative_path = record["relative_path"]
        sha256 = record["sha256"]
        size = record["size"]
        if (
            not isinstance(relative_path, str)
            or not isinstance(sha256, str)
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or relative_path in seen
            or "\\" in relative_path
        ):
            return False
        relative = PurePosixPath(relative_path)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative.as_posix() != relative_path
        ):
            return False
        root = relative.parts[0]
        if root == "templates":
            valid_path = (
                len(relative.parts) > 1
                and relative.suffix.lower() in self.template_suffixes
            )
        elif root == "models":
            valid_path = (
                len(relative.parts) > 1
                and relative.suffix.lower() in self.model_suffixes
            )
        elif root == "defaults":
            valid_path = len(relative.parts) == 2 and relative.name in (
                self.default_names | {"custom_combos.json"}
            )
        else:
            valid_path = False
        if (
            not valid_path
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            return False
        seen.add(relative_path)
        return True

    @staticmethod
    def _is_source_file(path: Path, source: Path) -> bool:
        if path.is_symlink() or not path.is_file():
            return False
        return path.resolve().is_relative_to(source)

    @staticmethod
    def _replace_destination(staging: Path, destination: Path) -> None:
        backup = staging.with_name(f"{staging.name}-previous")
        moved_existing = False
        try:
            if destination.exists():
                destination.replace(backup)
                moved_existing = True
            staging.replace(destination)
        except Exception:
            if moved_existing and backup.exists() and not destination.exists():
                backup.replace(destination)
            raise
        if moved_existing:
            shutil.rmtree(backup)

    def _copy(self, source: Path, target: Path, relative: Path) -> AssetRecord:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        data = target.read_bytes()
        return AssetRecord(
            relative_path=relative.as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
        )
