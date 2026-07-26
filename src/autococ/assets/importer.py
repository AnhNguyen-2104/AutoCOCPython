import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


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
