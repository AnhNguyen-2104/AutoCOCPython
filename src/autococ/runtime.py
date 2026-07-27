"""Runtime dispatch for the safe, single-session automation worker."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from autococ.adb.session import DeviceSession
from autococ.config.models import AppConfig, MainVillageSettings
from autococ.controller import CancellationToken
from autococ.domain import BotMode
from autococ.events import EventBus


class UnsupportedModeError(RuntimeError):
    """Raised when a dashboard mode has no runtime implementation yet."""


class MainVillageEngine(Protocol):
    def run(self, token: CancellationToken) -> None: ...


MainVillageFactory = Callable[[DeviceSession, MainVillageSettings, EventBus], MainVillageEngine]


class AutomationRuntime:
    """Create one Main Village engine from the configuration captured at Start."""

    def __init__(
        self,
        session: DeviceSession,
        config: AppConfig,
        events: EventBus,
        *,
        main_village_factory: MainVillageFactory | None = None,
    ) -> None:
        self._session = session
        self._config = config.model_copy(deep=True)
        self._events = events
        self._main_village_factory = main_village_factory

    def worker(self, mode: BotMode, token: CancellationToken) -> None:
        if mode is not BotMode.MAIN_VILLAGE:
            raise UnsupportedModeError(f"Chưa triển khai: {mode.value}")
        if self._main_village_factory is None:
            raise RuntimeError("Main Village runtime factory is not configured")
        settings = self._config.main_village.model_copy(deep=True)
        engine = self._main_village_factory(self._session, settings, self._events)
        engine.run(token)


__all__ = ["AutomationRuntime", "MainVillageFactory", "UnsupportedModeError"]
