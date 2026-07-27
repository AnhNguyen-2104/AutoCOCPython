"""Runtime dispatch for the safe, single-session automation worker."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from autococ.adb.session import DeviceSession
from autococ.config.models import AppConfig, BuilderBaseSettings, MainVillageSettings
from autococ.controller import CancellationToken
from autococ.domain import BotMode
from autococ.events import EventBus


class UnsupportedModeError(RuntimeError):
    """Raised when a dashboard mode has no runtime implementation yet."""


class MainVillageEngine(Protocol):
    def run(self, token: CancellationToken) -> None: ...


MainVillageFactory = Callable[[DeviceSession, MainVillageSettings, EventBus], MainVillageEngine]
RunnableEngine = MainVillageEngine
BuilderBaseFactory = Callable[[DeviceSession, BuilderBaseSettings, EventBus], RunnableEngine]


class AutomationRuntime:
    """Create one mode-specific engine from the configuration captured at Start."""

    def __init__(
        self,
        session: DeviceSession,
        config: AppConfig,
        events: EventBus,
        *,
        main_village_factory: MainVillageFactory | None = None,
        builder_base_factory: BuilderBaseFactory | None = None,
    ) -> None:
        self._session = session
        self._config = config.model_copy(deep=True)
        self._events = events
        self._main_village_factory = main_village_factory
        self._builder_base_factory = builder_base_factory

    def worker(self, mode: BotMode, token: CancellationToken) -> None:
        if mode is BotMode.MAIN_VILLAGE:
            if self._main_village_factory is None:
                raise RuntimeError("Main Village runtime factory is not configured")
            main_settings = self._config.main_village.model_copy(deep=True)
            engine = self._main_village_factory(self._session, main_settings, self._events)
            engine.run(token)
            return
        elif mode is BotMode.BUILDER_BASE:
            if self._builder_base_factory is None:
                raise RuntimeError("Builder Base runtime factory is not configured")
            builder_settings = self._config.builder_base.model_copy(deep=True)
            engine = self._builder_base_factory(self._session, builder_settings, self._events)
            engine.run(token)
            return
        else:
            raise UnsupportedModeError(f"Chưa triển khai: {mode.value}")


__all__ = [
    "AutomationRuntime",
    "BuilderBaseFactory",
    "MainVillageFactory",
    "RunnableEngine",
    "UnsupportedModeError",
]
