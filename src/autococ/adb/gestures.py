from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Literal, Protocol

import uiautomator2 as u2  # type: ignore[import-untyped]

MAX_CONNECTION_AGE_S = 1_800.0


class GestureError(RuntimeError):
    """A bounded uiautomator2 gesture could not be completed."""


GestureStage = Literal[
    "connection_starting",
    "connection_completed",
    "attempt_starting",
    "attempt_completed",
    "attempt_failed",
]


@dataclass(frozen=True, slots=True)
class GestureEvent:
    stage: GestureStage
    serial: str
    attempt: int | None = None
    elapsed_ms: float | None = None


GestureObserver = Callable[[GestureEvent], None]


class GestureObject(Protocol):
    def pinch_in(self, *, percent: int, steps: int) -> object: ...


class GestureDevice(Protocol):
    def __call__(self) -> GestureObject: ...


GestureConnector = Callable[[str], GestureDevice]
Clock = Callable[[], float]


@dataclass(slots=True)
class _Connection:
    device: GestureDevice
    connected_at: float


class UiautomatorGestureAdapter:
    def __init__(
        self,
        connector: GestureConnector = u2.connect,
        clock: Clock = monotonic,
    ) -> None:
        self._connector = connector
        self._clock = clock
        self._connections: dict[str, _Connection] = {}

    def pinch_in(
        self,
        serial: str,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None:
        if not serial or not 1 <= percent <= 100 or not 1 <= steps <= 100:
            raise ValueError("Invalid uiautomator2 pinch request")
        for attempt in range(2):
            attempt_number = attempt + 1
            attempt_started_at = self._clock()
            self._notify(
                observer,
                "attempt_starting",
                serial,
                attempt=attempt_number,
            )
            try:
                connection = self._connection(
                    serial,
                    attempt=attempt_number,
                    observer=observer,
                )
                result = connection.device().pinch_in(
                    percent=percent,
                    steps=steps,
                )
                if result is False:
                    raise RuntimeError("uiautomator2 pinch returned false")
            except Exception as error:
                self._connections.pop(serial, None)
                self._notify(
                    observer,
                    "attempt_failed",
                    serial,
                    attempt=attempt_number,
                    elapsed_ms=self._elapsed_ms(attempt_started_at),
                )
                if attempt == 1:
                    raise GestureError(f"uiautomator2 pinch failed for {serial}") from error
            else:
                self._notify(
                    observer,
                    "attempt_completed",
                    serial,
                    attempt=attempt_number,
                    elapsed_ms=self._elapsed_ms(attempt_started_at),
                )
                return

    def _connection(
        self,
        serial: str,
        *,
        attempt: int,
        observer: GestureObserver | None,
    ) -> _Connection:
        now = self._clock()
        cached = self._connections.get(serial)
        if cached is not None and now - cached.connected_at < MAX_CONNECTION_AGE_S:
            return cached
        self._notify(
            observer,
            "connection_starting",
            serial,
            attempt=attempt,
        )
        connected = _Connection(self._connector(serial), now)
        self._connections[serial] = connected
        self._notify(
            observer,
            "connection_completed",
            serial,
            attempt=attempt,
            elapsed_ms=self._elapsed_ms(now),
        )
        return connected

    def _elapsed_ms(self, started_at: float) -> float:
        return max(0.0, (self._clock() - started_at) * 1_000.0)

    @staticmethod
    def _notify(
        observer: GestureObserver | None,
        stage: GestureStage,
        serial: str,
        *,
        attempt: int,
        elapsed_ms: float | None = None,
    ) -> None:
        if observer is not None:
            observer(
                GestureEvent(
                    stage=stage,
                    serial=serial,
                    attempt=attempt,
                    elapsed_ms=elapsed_ms,
                )
            )
