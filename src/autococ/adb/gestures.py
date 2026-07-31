from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

import uiautomator2 as u2  # type: ignore[import-untyped]

MAX_CONNECTION_AGE_S = 1_800.0


class GestureError(RuntimeError):
    """A bounded uiautomator2 gesture could not be completed."""


class GestureDevice(Protocol):
    def pinch_in(self, percent: int, steps: int) -> object: ...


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

    def pinch_in(self, serial: str, *, percent: int = 80, steps: int = 10) -> None:
        if not serial or not 1 <= percent <= 100 or not 1 <= steps <= 100:
            raise ValueError("Invalid uiautomator2 pinch request")
        for attempt in range(2):
            try:
                connection = self._connection(serial)
                connection.device.pinch_in(percent, steps)
                return
            except Exception as error:
                self._connections.pop(serial, None)
                if attempt == 1:
                    raise GestureError(f"uiautomator2 pinch failed for {serial}") from error

    def _connection(self, serial: str) -> _Connection:
        now = self._clock()
        cached = self._connections.get(serial)
        if cached is not None and now - cached.connected_at < MAX_CONNECTION_AGE_S:
            return cached
        connected = _Connection(self._connector(serial), now)
        self._connections[serial] = connected
        return connected
