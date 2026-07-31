from typing import Protocol

from autococ.config.models import (
    AppConfig,
    BuilderBaseSettings,
    MainVillageSettings,
    WallUpgradePolicy,
)
from autococ.config.store import ConfigStore
from autococ.deployment.models import Direction
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate


class ScreenSize(Protocol):
    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...


class ConnectedSession(Protocol):
    serial: str

    def screen_size(self) -> ScreenSize: ...

    def capture_png(self) -> bytes: ...

    def revoke_input(self) -> None: ...


class EmulatorAdapter(Protocol):
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]: ...

    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]: ...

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
        self._connected_candidate: DeviceCandidate | None = None
        self._session_revoked = False
        self._online_candidates: dict[str, DeviceCandidate] = {}

    def refresh_devices(self) -> list[DeviceCandidate]:
        return self.adapter.discover(self.config.manual_adb_endpoint)

    def refresh_online_devices(self) -> list[DeviceCandidate]:
        return self.adapter.discover_online(self.config.manual_adb_endpoint)

    def apply_online_devices(
        self,
        candidates: list[DeviceCandidate],
        current_endpoint: str | None,
    ) -> str | None:
        self._session_revoked = False
        self._online_candidates = {
            candidate.endpoint: candidate
            for candidate in candidates
            if candidate.connected and candidate.source == "process"
        }
        connected = self._connected_candidate
        if connected is not None and connected.endpoint not in self._online_candidates:
            session = self._session
            if session is not None:
                session.revoke_input()
            self._session = None
            self._connected_candidate = None
            self._session_revoked = True
            self.status = "Chưa kết nối"
            self.endpoint = "—"
            self.resolution = "—"
            if self.config.allow_live_input:
                self.config.allow_live_input = False
                self.save()
        if not self._online_candidates:
            return None

        preferred = self.config.manual_adb_endpoint
        selected = next(
            (
                endpoint
                for endpoint in (current_endpoint, preferred)
                if endpoint is not None and endpoint in self._online_candidates
            ),
            next(iter(self._online_candidates)),
        )
        self.select_endpoint(selected)
        return selected

    def select_endpoint(self, endpoint: str) -> None:
        if endpoint not in self._online_candidates:
            raise RuntimeError(f"Thiết bị MuMuPlayer {endpoint} không còn online")
        if self.config.manual_adb_endpoint != endpoint:
            self.config.manual_adb_endpoint = endpoint
            self.save()

    def candidate_for_endpoint(self, endpoint: str) -> DeviceCandidate:
        try:
            return self._online_candidates[endpoint]
        except KeyError as error:
            raise RuntimeError(
                f"Thiết bị MuMuPlayer {endpoint} không còn online"
            ) from error

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        session = self.adapter.connect(candidate)
        size = session.screen_size()
        previous = self._session
        if previous is not None and previous is not session:
            previous.revoke_input()
        self._session = session
        self._connected_candidate = candidate
        self._session_revoked = False
        self.status = "Đã kết nối"
        self.endpoint = candidate.endpoint
        self.resolution = f"{size.width} × {size.height}"

    @property
    def connected_session(self) -> ConnectedSession | None:
        return self._session

    @property
    def session_revoked(self) -> bool:
        return self._session_revoked

    @property
    def has_verified_session(self) -> bool:
        candidate = self._connected_candidate
        current = (
            self._online_candidates.get(candidate.endpoint) if candidate is not None else None
        )
        return (
            self._session is not None
            and candidate is not None
            and current is not None
            and current.connected
            and current.source == "process"
        )

    def snapshot_config(self) -> AppConfig:
        return self.config.model_copy(deep=True)

    def capture_preview(self) -> bytes:
        if self._session is None:
            raise RuntimeError("MuMuPlayer chưa kết nối")
        return self._session.capture_png()

    def set_mode(self, mode: BotMode) -> None:
        self.config.selected_mode = mode
        self.save()

    def set_manual_adb_endpoint(self, endpoint: str) -> None:
        normalized = endpoint.strip()
        self.config.manual_adb_endpoint = normalized or None
        self.save()

    def set_allow_live_input(self, allowed: bool) -> None:
        self.config.allow_live_input = allowed
        self.save()

    def set_deployment_direction(self, direction: Direction) -> None:
        self.config.main_village.deployment_direction = direction
        self.save()

    def set_max_battles_per_run(self, value: int) -> None:
        settings = MainVillageSettings.model_validate(
            {
                **self.config.main_village.model_dump(),
                "max_battles_per_run": value,
            }
        )
        self.config.main_village = settings
        self.save()

    def set_one_battle_only(self, checked: bool) -> None:
        self.set_max_battles_per_run(1 if checked else 0)

    def update_builder_base_settings(
        self,
        *,
        two_stage_enabled: bool,
        ability_first_delay_s: float,
        ability_interval_s: float,
        ability_max_uses: int,
        max_battles_per_run: int,
    ) -> None:
        settings = BuilderBaseSettings.model_validate(
            {
                **self.config.builder_base.model_dump(),
                "two_stage_enabled": two_stage_enabled,
                "ability_first_delay_s": ability_first_delay_s,
                "ability_interval_s": ability_interval_s,
                "ability_max_uses": ability_max_uses,
                "max_battles_per_run": max_battles_per_run,
            }
        )
        self.config.builder_base = settings
        self.save()

    def update_main_resources(
        self,
        *,
        min_gold: int,
        min_elixir: int,
        min_dark_elixir: int,
        min_gold_elixir_sum: int,
    ) -> None:
        settings = MainVillageSettings.model_validate(
            {
                **self.config.main_village.model_dump(),
                "min_gold": min_gold,
                "min_elixir": min_elixir,
                "min_dark_elixir": min_dark_elixir,
                "min_gold_elixir_sum": min_gold_elixir_sum,
            }
        )
        self.config.main_village = settings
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
        policy = WallUpgradePolicy.model_validate(
            {
                **self.wall_policy_for(mode).model_dump(),
                "enabled": enabled,
                "after_attacks_enabled": after_attacks_enabled,
                "after_attacks_count": after_attacks_count,
                "when_resource_full_enabled": when_resource_full_enabled,
                "resource_mode": resource_mode,
            }
        )
        if mode is BotMode.MAIN_VILLAGE:
            self.config.main_village.wall = policy
        elif mode is BotMode.BUILDER_BASE:
            self.config.builder_base.wall = policy
        else:
            raise ValueError("Chính sách tường chỉ áp dụng cho Làng chính hoặc Làng đêm")
        self.save()

    def wall_policy_for(self, mode: BotMode) -> WallUpgradePolicy:
        if mode is BotMode.MAIN_VILLAGE:
            return self.config.main_village.wall
        if mode is BotMode.BUILDER_BASE:
            return self.config.builder_base.wall
        raise ValueError("Chính sách tường chỉ áp dụng cho Làng chính hoặc Làng đêm")

    def save(self) -> None:
        self.store.save(self.config)
