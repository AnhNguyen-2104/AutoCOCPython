import hashlib
import json
import shutil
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
        records: list[AssetRecord] = []
        template_root = source / "templates"
        if template_root.exists():
            for path in sorted(template_root.rglob("*")):
                if not path.is_file():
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
            if path.is_file():
                relative = Path("defaults") / name
                records.append(self._copy(path, destination / relative, relative))

        custom_combos = source / "bin" / "bin" / "user_configs" / "custom_combos.json"
        if custom_combos.is_file():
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

    def _copy(self, source: Path, target: Path, relative: Path) -> AssetRecord:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        data = target.read_bytes()
        return AssetRecord(
            relative_path=relative.as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
        )
