from collections.abc import Callable
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Lock, Thread

from autococ.emulators.mumu import DeviceCandidate


@dataclass(frozen=True, slots=True)
class DeviceScanResult:
    generation: int
    candidates: tuple[DeviceCandidate, ...] = ()
    error: Exception | None = None


class DeviceScanCoordinator:
    def __init__(self, scan: Callable[[], list[DeviceCandidate]]) -> None:
        self._scan = scan
        self._lock = Lock()
        self._results: SimpleQueue[DeviceScanResult] = SimpleQueue()
        self._generation = 0
        self._active = False
        self._closed = False

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def start(self) -> bool:
        with self._lock:
            if self._closed or self._active:
                return False
            self._generation += 1
            generation = self._generation
            self._active = True
        Thread(
            target=self._run,
            args=(generation,),
            name="autococ-device-scan",
            daemon=True,
        ).start()
        return True

    def _run(self, generation: int) -> None:
        try:
            result = DeviceScanResult(
                generation=generation,
                candidates=tuple(self._scan()),
            )
        except Exception as error:
            result = DeviceScanResult(generation=generation, error=error)
        self._results.put(result)

    def poll(self) -> DeviceScanResult | None:
        while True:
            try:
                result = self._results.get_nowait()
            except Empty:
                return None
            with self._lock:
                if self._closed or result.generation != self._generation:
                    continue
                self._active = False
                return result

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            self._active = False
