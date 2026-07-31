import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from io import BytesIO
from threading import Lock
from typing import Protocol

from PIL import Image, UnidentifiedImageError

from autococ.adb.gestures import GestureObserver
from autococ.adb.runner import CommandResult


class SessionRunner(Protocol):
    def wm_size(self, serial: str, timeout: float = 10) -> CommandResult: ...

    def screencap(self, serial: str, timeout: float = 10) -> bytes: ...

    def tap(self, serial: str, x: int, y: int) -> None: ...

    def swipe(
        self,
        serial: str,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None: ...

    def press_back(self, serial: str) -> None: ...

    def launch_clash_of_clans(self, serial: str) -> None: ...


class CancellationCheckpoint(Protocol):
    def checkpoint(self) -> None: ...

    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> AbstractContextManager[bool]: ...


class GenerationCheckpoint(CancellationCheckpoint, Protocol):
    def checkpoint_generation(self) -> int: ...


class GestureInput(Protocol):
    def pinch_in(
        self,
        serial: str,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ScreenSize:
    width: int
    height: int


class DeviceSession:
    def __init__(
        self,
        runner: SessionRunner,
        serial: str,
        *,
        gestures: GestureInput | None = None,
    ) -> None:
        self.runner = runner
        self.serial = serial
        self._gestures = gestures
        self._latest_frame_size: ScreenSize | None = None
        self._input_authority = Lock()
        self._input_revoked = False

    def screen_size(self) -> ScreenSize:
        result = self.runner.wm_size(self.serial)
        match = re.search(r"Physical size:\s*(\d+)x(\d+)", result.stdout)
        if match is None:
            raise RuntimeError(f"Unable to parse screen size: {result.stdout!r}")
        return ScreenSize(int(match.group(1)), int(match.group(2)))

    def capture_png(self) -> bytes:
        data = self.runner.screencap(self.serial)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ADB screencap did not return PNG data")
        return data

    def frame_size(self) -> ScreenSize:
        try:
            data = self.capture_png()
            with Image.open(BytesIO(data)) as image:
                image.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()
                size = ScreenSize(*image.size)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise RuntimeError("Unable to decode PNG frame dimensions") from error
        self._latest_frame_size = size
        return size

    def tap(self, token: CancellationCheckpoint, x: int, y: int) -> None:
        self._validate_point(x, y)
        self._dispatch_input(token, lambda: self.runner.tap(self.serial, x, y))

    def tap_observed(
        self,
        token: GenerationCheckpoint,
        x: int,
        y: int,
        *,
        observation_generation: int,
    ) -> bool:
        self._validate_point(x, y, allow_frame_capture=False)
        return self._dispatch_input(
            token,
            lambda: self.runner.tap(self.serial, x, y),
            observation_generation=observation_generation,
        )

    def swipe(
        self,
        token: CancellationCheckpoint,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None:
        self._validate_point(start_x, start_y)
        self._validate_point(end_x, end_y)
        if not 50 <= duration_ms <= 2000:
            raise ValueError("Swipe duration must be between 50 and 2000 ms")
        self._dispatch_input(
            token,
            lambda: self.runner.swipe(
                self.serial,
                start_x,
                start_y,
                end_x,
                end_y,
                duration_ms,
            ),
        )

    def press_back(self, token: CancellationCheckpoint) -> None:
        self._dispatch_input(token, lambda: self.runner.press_back(self.serial))

    def launch_clash_of_clans(self, token: CancellationCheckpoint) -> None:
        self._dispatch_input(
            token,
            lambda: self.runner.launch_clash_of_clans(self.serial),
        )

    def pinch_in(
        self,
        token: CancellationCheckpoint,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None:
        gestures = self._gestures
        if gestures is None:
            raise RuntimeError("uiautomator2 gestures are unavailable")
        self._dispatch_input(
            token,
            lambda: gestures.pinch_in(
                self.serial,
                percent=percent,
                steps=steps,
                observer=observer,
            ),
        )

    def revoke_input(self) -> None:
        with self._input_authority:
            self._input_revoked = True

    def _dispatch_input(
        self,
        token: CancellationCheckpoint | GenerationCheckpoint,
        dispatch: Callable[[], None],
        *,
        observation_generation: int | None = None,
    ) -> bool:
        with self._input_dispatch_lease(
            token,
            observation_generation=observation_generation,
        ) as authorized:
            if not authorized:
                return False
            dispatch()
            return True

    @contextmanager
    def _input_dispatch_lease(
        self,
        token: CancellationCheckpoint | GenerationCheckpoint,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        """Hold pause and session authority through the runner input call.

        The fixed lock order is token generation lease, then session input
        authority. Pause takes the token lease, revoke takes only the session
        authority, and neither path acquires the two in reverse.
        """
        with token.input_dispatch_lease(
            observation_generation=observation_generation
        ) as authorized:
            if not authorized:
                yield False
                return
            with self._input_authority:
                if self._input_revoked:
                    raise RuntimeError("Device input authority has been revoked")
                yield True

    def _validate_point(
        self,
        x: int,
        y: int,
        *,
        allow_frame_capture: bool = True,
    ) -> None:
        frame_size = self._latest_frame_size
        if frame_size is None:
            if not allow_frame_capture:
                raise RuntimeError(
                    "Generation-bound input requires a verified cached frame size"
                )
            frame_size = self.frame_size()
        if not 0 <= x < frame_size.width or not 0 <= y < frame_size.height:
            raise ValueError(f"Point ({x}, {y}) is outside frame {frame_size}")
