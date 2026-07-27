from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Event, Lock, Thread, current_thread
from time import monotonic

from autococ.domain import BotMode
from autococ.events import BotEvent, BotState, EventBus


class CancelledError(RuntimeError):
    pass


class CancellationToken:
    def __init__(self, stopped: Event, resumed: Event) -> None:
        self._stopped = stopped
        self._resumed = resumed
        self._generation_lock = Lock()
        self._observation_generation = 0

    def checkpoint(self) -> None:
        """Raise when cancellation is requested or wait until a pause is resumed.

        Workers must call this before every external side effect and between
        multi-step actions so cancellation remains cooperative and prompt.
        """
        while not self._resumed.wait(timeout=0.1):
            if self._stopped.is_set():
                raise CancelledError
        if self._stopped.is_set():
            raise CancelledError

    def checkpoint_generation(self) -> int:
        """Return the pause generation after honoring cancellation and pause."""
        while True:
            self.checkpoint()
            with self._generation_lock:
                if self._stopped.is_set():
                    raise CancelledError
                if self._resumed.is_set():
                    return self._observation_generation

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        """Hold final pause authorization through one external input dispatch.

        Controller state is released before waiting for this generation lease.
        Input dispatch then acquires the device-session lease and never reverses
        that token-to-session order. Stop remains cooperative and may be
        observed at the next checkpoint.
        """
        while True:
            self.checkpoint()
            with self._generation_lock:
                if self._stopped.is_set():
                    raise CancelledError
                if not self._resumed.is_set():
                    continue
                if (
                    observation_generation is not None
                    and self._observation_generation != observation_generation
                ):
                    yield False
                    return
                yield True
                return

    def _pause_observations(self) -> bool:
        with self._generation_lock:
            if self._stopped.is_set() or self._resumed.is_set():
                return False
            self._observation_generation += 1
            return True

    def wait(self, seconds: float) -> None:
        deadline = monotonic() + seconds
        while True:
            self.checkpoint()
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            self._stopped.wait(timeout=min(remaining, 0.1))


Worker = Callable[[BotMode, CancellationToken], None]


class BotController:
    def __init__(self, events: EventBus) -> None:
        self.events = events
        self._state = BotState.IDLE
        self._lock = Lock()
        self._stopped = Event()
        self._resumed = Event()
        self._resumed.set()
        self._thread: Thread | None = None
        self._token: CancellationToken | None = None

    @property
    def state(self) -> BotState:
        with self._lock:
            return self._state

    def _set_state_locked(self, state: BotState, message: str) -> None:
        self._state = state
        self.events.publish(BotEvent(state=state, message=message))

    def start(self, mode: BotMode, worker: Worker) -> None:
        """Run one worker with a preflight cancellation checkpoint.

        Cancellation is cooperative: a worker that has crossed the preflight
        must reach its next token checkpoint before it observes a later stop.
        """
        def run() -> None:
            try:
                token.checkpoint()
                worker(mode, token)
            except CancelledError:
                pass
            except Exception as error:
                with self._lock:
                    if not self._stopped.is_set():
                        self._set_state_locked(BotState.ERROR, str(error))
            finally:
                with self._lock:
                    if self._thread is current_thread():
                        if self._state is not BotState.ERROR:
                            self._set_state_locked(BotState.IDLE, "Stopped")
                        self._thread = None
                        self._token = None

        with self._lock:
            if self._thread is not None:
                raise RuntimeError("Bot worker is already running")
            self._stopped.clear()
            token = CancellationToken(self._stopped, self._resumed)
            self._token = token
            state = BotState.RUNNING if self._resumed.is_set() else BotState.PAUSED
            self._set_state_locked(state, f"Started {mode.value}")
            self._thread = Thread(target=run, name="autococ-bot", daemon=True)
            self._thread.start()

    def pause(self) -> None:
        token: CancellationToken | None = None
        with self._lock:
            if (
                self._thread is not None
                and not self._stopped.is_set()
                and self._token is not None
            ):
                if not self._resumed.is_set():
                    return
                token = self._token
                self._resumed.clear()
            else:
                self._resumed.clear()
        if token is None or not token._pause_observations():
            return
        with self._lock:
            if (
                self._token is token
                and self._thread is not None
                and not self._stopped.is_set()
                and not self._resumed.is_set()
            ):
                self._set_state_locked(BotState.PAUSED, "Paused")

    def resume(self) -> None:
        with self._lock:
            self._resumed.set()
            if (
                self._thread is not None
                and self._state is BotState.PAUSED
                and not self._stopped.is_set()
            ):
                self._set_state_locked(BotState.RUNNING, "Resumed")

    def stop(self) -> bool:
        """Request non-blocking cancellation and wake any paused worker."""
        with self._lock:
            if self._thread is None:
                if self._state is BotState.ERROR:
                    self._set_state_locked(BotState.IDLE, "Stopped")
                    return True
                return False
            if not self._stopped.is_set():
                self._set_state_locked(BotState.STOPPING, "Stopping")
                self._stopped.set()
                self._resumed.set()
                return True
            return False

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
