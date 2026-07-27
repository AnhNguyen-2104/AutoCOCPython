import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkstemp
from uuid import uuid4

from pydantic import ValidationError

from autococ.config.models import AppConfig


class ConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> AppConfig:
        if not self.path.exists():
            config = AppConfig()
            self.save(config)
            return config
        try:
            raw = self.path.read_text(encoding="utf-8")
            config = AppConfig.model_validate_json(raw)
        except (OSError, ValueError, ValidationError):
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup = self.path.with_name(f"{self.path.stem}.invalid-{stamp}-{uuid4().hex}.json")
            self.path.replace(backup)
            config = AppConfig()
            self.save(config)
            return config
        normalized = f"{config.model_dump_json(indent=2)}\n"
        if raw != normalized:
            self.save(config)
        return config

    def save(self, config: AppConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, raw_path = mkstemp(
            prefix=f"{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        temp_path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(config.model_dump_json(indent=2))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        finally:
            temp_path.unlink(missing_ok=True)
