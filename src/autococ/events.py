from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from queue import Empty, SimpleQueue
from typing import Any


class BotState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class BotEvent:
    state: BotState
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class EventBus:
    def __init__(self) -> None:
        self._queue: SimpleQueue[BotEvent] = SimpleQueue()

    def publish(self, event: BotEvent) -> None:
        self._queue.put(event)

    def drain(self, limit: int | None = None) -> list[BotEvent]:
        events: list[BotEvent] = []
        while limit is None or len(events) < limit:
            try:
                events.append(self._queue.get_nowait())
            except Empty:
                return events
        return events
