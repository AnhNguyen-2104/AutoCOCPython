from typing import Protocol

from autococ.config.models import AppConfig, WallUpgradePolicy
from autococ.config.store import ConfigStore
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate


class ScreenSize(Protocol):
    width: int
    height: int


class ConnectedSession(Protocol):
    serial: str

    def screen_size(self) -> ScreenSize: ...

    def capture_png(self) -> bytes: ...


class EmulatorAdapter(Protocol):
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]: ...

    def connect(self, candidate: DeviceCandidate) -> ConnectedSession: ...


class DashboardViewModel:
    def __init__(self, store: ConfigStore, adapter: EmulatorAdapter) -> None:
        self.store = store
        self.adapter = adapter
        self.config: AppConfig = store.load()
        self.status = "Chưa kết nối"
        self.endpoint = "—"
        self.resolution = "—"
        self._session: ConnectedSession | None = None

    def refresh_devices(self) -> list[DeviceCandidate]:
        return self.adapter.discover(self.config.manual_adb_endpoint)

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        session = self.adapter.connect(candidate)
        size = session.screen_size()
        self._session = session
        self.status = "Đã kết nối"
        self.endpoint = candidate.endpoint
        self.resolution = f"{size.width} × {size.height}"

    def capture_preview(self) -> bytes:
        if self._session is None:
            raise RuntimeError("MuMuPlayer chưa kết nối")
        return self._session.capture_png()

    def set_mode(self, mode: BotMode) -> None:
        self.config.selected_mode = mode
        self.save()

    def update_main_resources(
        self,
        *,
        min_gold: int,
        min_elixir: int,
        min_dark_elixir: int,
        min_gold_elixir_sum: int,
    ) -> None:
        settings = self.config.main_village
        settings.min_gold = min_gold
        settings.min_elixir = min_elixir
        settings.min_dark_elixir = min_dark_elixir
        settings.min_gold_elixir_sum = min_gold_elixir_sum
        self.save()

    def update_wall_policy(
        self,
        mode: BotMode,
        *,
        enabled: bool,
        after_attacks_enabled: bool,
        after_attacks_count: int,
        when_resource_full_enabled: bool,
        resource_mode: WallResourceMode,
    ) -> None:
        policy = self.wall_policy_for(mode)
        policy.enabled = enabled
        policy.after_attacks_enabled = after_attacks_enabled
        policy.after_attacks_count = after_attacks_count
        policy.when_resource_full_enabled = when_resource_full_enabled
        policy.resource_mode = resource_mode
        self.save()

    def wall_policy_for(self, mode: BotMode) -> WallUpgradePolicy:
        if mode is BotMode.MAIN_VILLAGE:
            return self.config.main_village.wall
        if mode is BotMode.BUILDER_BASE:
            return self.config.builder_base.wall
        raise ValueError("Chính sách tường chỉ áp dụng cho Làng chính hoặc Làng đêm")

    def save(self) -> None:
        self.store.save(self.config)
