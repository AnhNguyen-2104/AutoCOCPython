import os
from collections import deque
from collections.abc import Callable, Iterable
from contextlib import suppress
from io import BytesIO
from tkinter import TclError, messagebox
from typing import cast

import customtkinter as ctk  # type: ignore[import-untyped]
from PIL import Image
from pydantic import ValidationError

from autococ.activity_log import MAX_ACTIVITY_LINES, ActivityJournal
from autococ.adb.session import DeviceSession
from autococ.config.models import AppConfig
from autococ.controller import BotController
from autococ.deployment.models import Direction
from autococ.domain import BotMode, WallResourceMode
from autococ.events import BotEvent, BotState, EventBus
from autococ.runtime import AutomationRuntime
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult
from autococ.ui.view_model import DashboardViewModel

MODE_LABELS = {
    "Làng chính": BotMode.MAIN_VILLAGE,
    "Làng đêm": BotMode.BUILDER_BASE,
    "Trò chơi Hội": BotMode.CLAN_GAMES,
}

RESOURCE_LABELS = {
    "Vàng": WallResourceMode.GOLD,
    "Dầu": WallResourceMode.ELIXIR,
    "Cả hai": WallResourceMode.BOTH,
}
MAX_EVENTS_PER_TICK = 25
MAX_EVENT_MESSAGE_CHARS = 40
DEVICE_SCAN_HEARTBEAT_MS = 5000
DEPLOYMENT_DIRECTIONS = tuple(direction.value for direction in Direction)
SESSION_LOOT_FIELDS = ("gold", "elixir", "dark_elixir")
RuntimeFactory = Callable[[DeviceSession, AppConfig, EventBus], AutomationRuntime]
SCANNING_LABEL = "Đang quét…"
NO_DEVICES_LABEL = "Không tìm thấy MuMu online"


class AutoCOCApp(ctk.CTk):  # type: ignore[misc]
    def __init__(
        self,
        view_model: DashboardViewModel,
        controller: BotController,
        event_bus: EventBus,
        runtime_factory: RuntimeFactory,
        activity_journal: ActivityJournal,
    ) -> None:
        super().__init__()
        self.view_model = view_model
        self.controller = controller
        self.event_bus = event_bus
        self.runtime_factory = runtime_factory
        self.activity_journal = activity_journal
        self._activity_lines: deque[str] = deque(maxlen=MAX_ACTIVITY_LINES)
        self._bot_state = BotState.IDLE
        self._start_requested = False
        self._stop_requested = False
        self._closed = False
        self._after_id: str | None = None
        self._scan_after_id: str | None = None
        self._scan_is_interactive = False
        self._device_endpoints: tuple[str, ...] = ()
        self._device_scan = DeviceScanCoordinator(self.view_model.refresh_online_devices)
        self.resource_variables: dict[str, ctk.StringVar] = {}
        self.session_loot = {name: 0 for name in SESSION_LOOT_FIELDS}
        self.session_loot_variables: dict[str, ctk.StringVar] = {}
        self.title("COC Auto Python")
        self.geometry("1500x880")
        self.minsize(1200, 760)
        ctk.set_appearance_mode("dark")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_navigation()
        self._build_main_page()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self._schedule_refresh()
        self._start_device_scan(interactive=False)
        self._schedule_device_scan_heartbeat()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="COC Auto Python", font=("", 20, "bold")).pack(
            side="left", padx=18, pady=14
        )
        self.mode = ctk.CTkOptionMenu(
            header,
            values=list(MODE_LABELS),
            command=self._mode_changed,
        )
        self.mode.set(self._label_for_mode(self.view_model.config.selected_mode))
        self.mode.pack(side="left", padx=18)
        self.status_label = ctk.CTkLabel(header, text="MuMu: Chưa kết nối")
        self.status_label.pack(side="left", padx=12)
        self.endpoint_label = ctk.CTkLabel(header, text="—")
        self.endpoint_label.pack(side="left", padx=12)
        self.resolution_label = ctk.CTkLabel(header, text="—")
        self.resolution_label.pack(side="left", padx=12)
        self.event_label = ctk.CTkLabel(header, text="Bot: Sẵn sàng")
        self.event_label.pack(side="left", padx=12)
        self.connect_button = ctk.CTkButton(
            header,
            text="Kết nối",
            command=self._connect,
            state="disabled",
        )
        self.connect_button.pack(side="right", padx=18)
        self.stop_button = ctk.CTkButton(
            header,
            text="Dừng",
            fg_color="#b83232",
            command=lambda: AutoCOCApp._stop(self),
            state="disabled",
        )
        self.stop_button.pack(side="right", padx=6)
        self.pause_button = ctk.CTkButton(
            header,
            text="Tạm dừng",
            command=lambda: AutoCOCApp._toggle_pause(self),
            state="disabled",
        )
        self.pause_button.pack(side="right", padx=6)
        self.start_button = ctk.CTkButton(
            header,
            text="Bắt đầu",
            command=lambda: AutoCOCApp._start(self),
            state="disabled",
        )
        self.start_button.pack(side="right", padx=6)

    def _build_navigation(self) -> None:
        navigation = ctk.CTkFrame(self, width=210, corner_radius=0)
        navigation.grid(row=1, column=0, sticky="nsw")
        for label in [
            "Tổng quan",
            "Làng chính",
            "Làng đêm",
            "Trò chơi Hội",
            "Combo",
            "Cài đặt",
        ]:
            ctk.CTkButton(
                navigation,
                text=label,
                anchor="w",
                fg_color="transparent",
            ).pack(fill="x", padx=12, pady=6)

    def _build_main_page(self) -> None:
        self.page = ctk.CTkFrame(self)
        self.page.grid(row=1, column=1, sticky="nsew", padx=12, pady=12)
        self.page.grid_columnconfigure((0, 1), weight=1)
        self.page.grid_rowconfigure(1, weight=1)
        self._render_mode_page()

    def _render_mode_page(self) -> None:
        for child in self.page.winfo_children():
            child.destroy()
        mode = self.view_model.config.selected_mode
        title = self._label_for_mode(mode)
        ctk.CTkLabel(self.page, text=f"Cấu hình {title}", font=("", 24, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=12
        )
        settings = ctk.CTkScrollableFrame(self.page)
        settings.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self._build_connection_settings(settings)
        if mode is BotMode.MAIN_VILLAGE:
            self._build_resource_settings(settings)
            self._build_wall_settings(settings, mode)
        elif mode is BotMode.BUILDER_BASE:
            self._build_builder_base_settings(settings)
            self._build_wall_settings(settings, mode)
        else:
            ctk.CTkLabel(settings, text=self._mode_message(mode)).pack(padx=12, pady=12)
        self._build_monitor()

    def _build_connection_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(
            section,
            text="Thiết bị MuMuPlayer",
            font=("", 17, "bold"),
        ).pack(anchor="w", padx=12, pady=10)
        ctk.CTkLabel(
            section,
            text="Chỉ hiển thị thiết bị MuMu đang online và kết nối được.",
        ).pack(anchor="w", padx=12, pady=4)
        row = ctk.CTkFrame(section, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=10)
        current = self.view_model.config.manual_adb_endpoint or NO_DEVICES_LABEL
        self.device_endpoint = ctk.StringVar(value=current)
        self.device_menu = ctk.CTkOptionMenu(
            row,
            values=[NO_DEVICES_LABEL],
            variable=self.device_endpoint,
            command=self._device_selected,
            state="disabled",
        )
        self.device_menu.pack(side="left", fill="x", expand=True)
        self.scan_button = ctk.CTkButton(
            row,
            text="Quét lại",
            width=100,
            command=self._start_device_scan,
        )
        self.scan_button.pack(side="left", padx=(10, 0))
        self.live_input = ctk.BooleanVar(
            value=getattr(self.view_model.config, "allow_live_input", False)
        )
        ctk.CTkCheckBox(
            section,
            text="Cho phép thao tác trực tiếp (cho phép chạm/vuốt)",
            variable=self.live_input,
            command=lambda: AutoCOCApp._save_live_input(self),
        ).pack(anchor="w", padx=12, pady=(0, 10))
        self._render_device_controls()

    def _build_monitor(self) -> None:
        monitor = ctk.CTkFrame(self.page)
        monitor.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        ctk.CTkLabel(monitor, text="Giám sát", font=("", 18, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        session_loot = ctk.CTkFrame(monitor)
        session_loot.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(session_loot, text="Tài nguyên phiên", font=("", 16, "bold")).pack(
            anchor="w", padx=10, pady=(8, 4)
        )
        self.session_loot_variables = {
            name: ctk.StringVar(value=AutoCOCApp._format_session_loot(self.session_loot[name]))
            for name in SESSION_LOOT_FIELDS
        }
        for label, name in (("Vàng", "gold"), ("Dầu", "elixir"), ("Dầu đen", "dark_elixir")):
            row = ctk.CTkFrame(session_loot, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=2)
            ctk.CTkLabel(row, text=label, width=110, anchor="w").pack(side="left")
            ctk.CTkLabel(row, textvariable=self.session_loot_variables[name]).pack(
                side="left"
            )
        self.preview = ctk.CTkLabel(
            monitor,
            text="Kết nối MuMuPlayer để xem màn hình",
            width=600,
            height=340,
        )
        self.preview.pack(fill="both", expand=True, padx=12, pady=12)
        ctk.CTkButton(monitor, text="Chụp màn hình", command=self._capture).pack(pady=10)
        ctk.CTkLabel(monitor, text="Nhật ký hoạt động", font=("", 18, "bold")).pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        self.activity_textbox = ctk.CTkTextbox(monitor, height=180)
        self.activity_textbox.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.activity_textbox.configure(state="disabled")
        AutoCOCApp._render_activity_display(self)
        activity_controls = ctk.CTkFrame(monitor, fg_color="transparent")
        activity_controls.pack(fill="x", padx=12, pady=(0, 12))
        ctk.CTkButton(
            activity_controls,
            text="Xóa hiển thị",
            command=self._clear_activity_display,
        ).pack(side="left")
        ctk.CTkButton(
            activity_controls,
            text="Mở thư mục log",
            command=self._open_log_directory,
        ).pack(side="left", padx=8)

    def _render_activity_display(self) -> None:
        self.activity_textbox.configure(state="normal")
        self.activity_textbox.delete("1.0", "end")
        if self._activity_lines:
            self.activity_textbox.insert("1.0", "\n".join(self._activity_lines))
        self.activity_textbox.configure(state="disabled")

    def _append_activity_lines(self, lines: Iterable[str]) -> None:
        new_lines = tuple(lines)
        if not new_lines:
            return
        self._activity_lines.extend(new_lines)
        AutoCOCApp._render_activity_display(self)
        self.activity_textbox.see("end")

    def _clear_activity_display(self) -> None:
        self._activity_lines.clear()
        AutoCOCApp._render_activity_display(self)

    def _open_log_directory(self) -> None:
        try:
            self.activity_journal.log_dir.mkdir(parents=True, exist_ok=True)
            os.startfile(self.activity_journal.log_dir)
        except OSError as error:
            messagebox.showerror("Mở thư mục log thất bại", str(error))

    def _build_resource_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(section, text="Ngưỡng tài nguyên", font=("", 17, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        values = [
            ("Vàng tối thiểu", "min_gold", self.view_model.config.main_village.min_gold),
            ("Dầu tối thiểu", "min_elixir", self.view_model.config.main_village.min_elixir),
            (
                "Dầu đen tối thiểu",
                "min_dark_elixir",
                self.view_model.config.main_village.min_dark_elixir,
            ),
            (
                "Tổng vàng + dầu",
                "min_gold_elixir_sum",
                self.view_model.config.main_village.min_gold_elixir_sum,
            ),
        ]
        self.resource_variables.clear()
        for label, field, value in values:
            row = ctk.CTkFrame(section, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=4)
            ctk.CTkLabel(row, text=label, width=180, anchor="w").pack(side="left")
            variable = ctk.StringVar(value=str(value))
            self.resource_variables[field] = variable
            entry = ctk.CTkEntry(row, textvariable=variable)
            entry.pack(side="left", fill="x", expand=True)
            entry.bind("<FocusOut>", self._save_main_settings)
        self.one_battle_only = ctk.BooleanVar(
            value=self.view_model.config.main_village.max_battles_per_run > 0
        )
        ctk.CTkCheckBox(
            section,
            text="Chỉ chạy 1 trận rồi dừng",
            variable=self.one_battle_only,
            command=lambda: AutoCOCApp._save_one_battle_only(self),
        ).pack(anchor="w", padx=12, pady=6)
        direction_row = ctk.CTkFrame(section, fg_color="transparent")
        direction_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(direction_row, text="Hướng thả quân", width=180, anchor="w").pack(
            side="left"
        )
        self.deployment_direction = ctk.StringVar(
            value=str(
                getattr(self.view_model.config.main_village, "deployment_direction", "top_left")
            )
        )
        ctk.CTkOptionMenu(
            direction_row,
            values=list(DEPLOYMENT_DIRECTIONS),
            variable=self.deployment_direction,
            command=lambda value: AutoCOCApp._save_deployment_direction(self, value),
        ).pack(side="left", fill="x", expand=True)

    def _build_builder_base_settings(self, parent: ctk.CTkScrollableFrame) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(section, text="Làng đêm", font=("", 17, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        settings = self.view_model.config.builder_base
        self.builder_two_stage = ctk.BooleanVar(value=settings.two_stage_enabled)
        ctk.CTkCheckBox(
            section,
            text="Đánh đủ hai khu vực",
            variable=self.builder_two_stage,
            command=self._save_builder_base_settings,
        ).pack(anchor="w", padx=12, pady=6)
        values = [
            ("Kỹ năng lần đầu (giây)", "ability_first_delay_s", settings.ability_first_delay_s),
            ("Lặp kỹ năng mỗi (giây)", "ability_interval_s", settings.ability_interval_s),
            ("Số lần kỹ năng tối đa", "ability_max_uses", settings.ability_max_uses),
            (
                "Số trận mỗi lần chạy (0 = liên tục)",
                "max_battles_per_run",
                settings.max_battles_per_run,
            ),
        ]
        self.builder_variables: dict[str, ctk.StringVar] = {}
        for label, field, value in values:
            row = ctk.CTkFrame(section, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=4)
            ctk.CTkLabel(row, text=label, width=250, anchor="w").pack(side="left")
            variable = ctk.StringVar(value=str(value))
            self.builder_variables[field] = variable
            entry = ctk.CTkEntry(row, textvariable=variable)
            entry.pack(side="left", fill="x", expand=True)
            entry.bind("<FocusOut>", self._save_builder_base_settings)

    def _build_wall_settings(self, parent: ctk.CTkScrollableFrame, mode: BotMode) -> None:
        section = ctk.CTkFrame(parent)
        section.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(section, text="Tự động nâng tường", font=("", 17, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        policy = self.view_model.wall_policy_for(mode)
        self.wall_enabled = ctk.BooleanVar(value=policy.enabled)
        self.wall_after_enabled = ctk.BooleanVar(value=policy.after_attacks_enabled)
        self.wall_full_enabled = ctk.BooleanVar(value=policy.when_resource_full_enabled)
        self.wall_after_count = ctk.StringVar(value=str(policy.after_attacks_count))
        self.wall_resource = ctk.StringVar(value=self._label_for_resource(policy.resource_mode))
        ctk.CTkCheckBox(
            section, text="Bật", variable=self.wall_enabled, command=self._save_wall_settings
        ).pack(anchor="w", padx=12, pady=6)
        attack_row = ctk.CTkFrame(section, fg_color="transparent")
        attack_row.pack(fill="x", padx=12, pady=6)
        ctk.CTkCheckBox(
            attack_row,
            text="Sau X trận",
            variable=self.wall_after_enabled,
            command=self._save_wall_settings,
        ).pack(side="left")
        attack_entry = ctk.CTkEntry(attack_row, width=90, textvariable=self.wall_after_count)
        attack_entry.pack(side="left", padx=10)
        attack_entry.bind("<FocusOut>", self._save_wall_settings)
        ctk.CTkCheckBox(
            section,
            text="Khi đầy tài nguyên",
            variable=self.wall_full_enabled,
            command=self._save_wall_settings,
        ).pack(anchor="w", padx=12, pady=6)
        ctk.CTkSegmentedButton(
            section,
            values=list(RESOURCE_LABELS),
            variable=self.wall_resource,
            command=lambda _: self._save_wall_settings(),
        ).pack(fill="x", padx=12, pady=10)
        ctk.CTkLabel(section, text="Một trong hai điều kiện").pack(anchor="w", padx=12, pady=2)
        ctk.CTkLabel(section, text="Ưu tiên tường cấp thấp nhất").pack(
            anchor="w", padx=12, pady=8
        )
        if mode is BotMode.BUILDER_BASE:
            ctk.CTkLabel(section, text="Chính sách chỉ được lưu, chưa thực thi.").pack(
                anchor="w", padx=12, pady=(0, 8)
            )

    def _save_main_settings(self, event: object | None = None) -> None:
        del event
        try:
            self.view_model.update_main_resources(
                min_gold=int(self.resource_variables["min_gold"].get()),
                min_elixir=int(self.resource_variables["min_elixir"].get()),
                min_dark_elixir=int(self.resource_variables["min_dark_elixir"].get()),
                min_gold_elixir_sum=int(self.resource_variables["min_gold_elixir_sum"].get()),
            )
        except (ValidationError, ValueError):
            messagebox.showerror("Cấu hình không hợp lệ", "Ngưỡng phải là số nguyên không âm.")

    def _save_wall_settings(self, event: object | None = None) -> None:
        del event
        try:
            self.view_model.update_wall_policy(
                self.view_model.config.selected_mode,
                enabled=self.wall_enabled.get(),
                after_attacks_enabled=self.wall_after_enabled.get(),
                after_attacks_count=int(self.wall_after_count.get()),
                when_resource_full_enabled=self.wall_full_enabled.get(),
                resource_mode=RESOURCE_LABELS[self.wall_resource.get()],
            )
        except (KeyError, ValidationError, ValueError):
            messagebox.showerror(
                "Cấu hình không hợp lệ",
                "Số trận phải là số nguyên lớn hơn 0.",
            )

    def _save_builder_base_settings(self, event: object | None = None) -> None:
        del event
        try:
            self.view_model.update_builder_base_settings(
                two_stage_enabled=self.builder_two_stage.get(),
                ability_first_delay_s=float(self.builder_variables["ability_first_delay_s"].get()),
                ability_interval_s=float(self.builder_variables["ability_interval_s"].get()),
                ability_max_uses=int(self.builder_variables["ability_max_uses"].get()),
                max_battles_per_run=int(self.builder_variables["max_battles_per_run"].get()),
            )
        except (ValidationError, ValueError):
            messagebox.showerror(
                "Cấu hình không hợp lệ",
                "Kiểm tra thời gian kỹ năng, số lần dùng và số trận chạy.",
            )

    def _save_live_input(self) -> None:
        self.view_model.set_allow_live_input(self.live_input.get())
        AutoCOCApp._sync_runtime_controls(self)

    def _save_one_battle_only(self) -> None:
        self.view_model.set_one_battle_only(self.one_battle_only.get())

    def _save_deployment_direction(self, value: str) -> None:
        try:
            self.view_model.set_deployment_direction(Direction(value))
        except ValueError:
            messagebox.showerror("Cấu hình không hợp lệ", "Hướng thả quân không hợp lệ.")

    @staticmethod
    def _mode_message(mode: BotMode) -> str:
        return "" if mode in {BotMode.MAIN_VILLAGE, BotMode.BUILDER_BASE} else "Chưa triển khai"

    def _can_start(self) -> bool:
        return (
            self.view_model.config.selected_mode
            in {BotMode.MAIN_VILLAGE, BotMode.BUILDER_BASE}
            and self.view_model.config.allow_live_input
            and self.view_model.has_verified_session
            and getattr(self, "_bot_state", BotState.IDLE) is BotState.IDLE
            and not getattr(self, "_start_requested", False)
            and not getattr(self, "_stop_requested", False)
        )

    def _sync_runtime_controls(self) -> None:
        state = getattr(self, "_bot_state", BotState.IDLE)
        running = state in {BotState.RUNNING, BotState.PAUSED}
        stoppable = state in {BotState.RUNNING, BotState.PAUSED, BotState.ERROR}
        start_requested = getattr(self, "_start_requested", False)
        stop_requested = getattr(self, "_stop_requested", False)
        busy = running or state is BotState.STOPPING or start_requested or stop_requested
        start = getattr(self, "start_button", None)
        pause = getattr(self, "pause_button", None)
        stop = getattr(self, "stop_button", None)
        if start is not None:
            start.configure(
                state="disabled" if busy or not AutoCOCApp._can_start(self) else "normal"
            )
        if pause is not None:
            pause.configure(
                text="Tiếp tục" if state is BotState.PAUSED else "Tạm dừng",
                state="normal" if running and not stop_requested else "disabled",
            )
        if stop is not None:
            stop.configure(state="normal" if stoppable and not stop_requested else "disabled")

    def _start(self) -> None:
        if getattr(self, "_start_requested", False) or not AutoCOCApp._can_start(self):
            AutoCOCApp._sync_runtime_controls(self)
            return
        session = self.view_model.connected_session
        if session is None:
            AutoCOCApp._sync_runtime_controls(self)
            return
        runtime = self.runtime_factory(
            cast(DeviceSession, session),
            self.view_model.snapshot_config(),
            self.event_bus,
        )
        self.controller.start(self.view_model.config.selected_mode, runtime.worker)
        if self.view_model.config.selected_mode is BotMode.MAIN_VILLAGE:
            AutoCOCApp._reset_session_loot(self)
        self._start_requested = True
        AutoCOCApp._sync_runtime_controls(self)

    def _toggle_pause(self) -> None:
        if self._bot_state is BotState.PAUSED:
            self.controller.resume()
        elif self._bot_state is BotState.RUNNING:
            self.controller.pause()
        AutoCOCApp._sync_runtime_controls(self)

    def _stop(self) -> None:
        self.controller.stop()
        self._stop_requested = True
        AutoCOCApp._sync_runtime_controls(self)

    def _mode_changed(self, label: str) -> None:
        self.view_model.set_mode(MODE_LABELS[label])
        self._render_mode_page()
        AutoCOCApp._sync_runtime_controls(self)

    def _start_device_scan(self, *, interactive: bool = True) -> None:
        if self._closed or not self._device_scan.start():
            return
        self._scan_is_interactive = interactive
        self.device_endpoint.set(SCANNING_LABEL)
        self.device_menu.configure(values=[SCANNING_LABEL], state="disabled")
        self.connect_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")

    def _poll_device_scan(self) -> None:
        result = self._device_scan.poll()
        if result is not None:
            self._apply_device_scan_result(result)

    def _device_scan_heartbeat(self) -> None:
        self._scan_after_id = None
        if self._closed:
            return
        self._start_device_scan(interactive=False)
        self._schedule_device_scan_heartbeat()

    def _schedule_device_scan_heartbeat(self) -> None:
        if not self._closed and self._scan_after_id is None:
            self._scan_after_id = self.after(
                DEVICE_SCAN_HEARTBEAT_MS,
                self._device_scan_heartbeat,
            )

    def _cancel_device_scan_heartbeat(self) -> None:
        callback_id = self._scan_after_id
        self._scan_after_id = None
        if callback_id is not None:
            with suppress(TclError):
                self.after_cancel(callback_id)

    def _apply_device_scan_result(self, result: DeviceScanResult) -> None:
        if self._closed:
            return
        interactive = getattr(self, "_scan_is_interactive", True)
        self._scan_is_interactive = False
        current = self.device_endpoint.get()
        if current in {SCANNING_LABEL, NO_DEVICES_LABEL}:
            current = ""
        if result.error is not None:
            self._device_endpoints = ()
            self.view_model.apply_online_devices([], current_endpoint=None)
            AutoCOCApp._stop_for_revoked_session(self)
            self._render_device_controls()
            if interactive:
                messagebox.showerror("Quét MuMu thất bại", str(result.error))
            else:
                self.view_model.status = f"Quét MuMu thất bại: {result.error}"
            return

        candidates = list(result.candidates)
        selected = self.view_model.apply_online_devices(
            candidates,
            current_endpoint=current or None,
        )
        AutoCOCApp._stop_for_revoked_session(self)
        self._device_endpoints = tuple(candidate.endpoint for candidate in candidates)
        self._render_device_controls(selected)

    def _stop_for_revoked_session(self) -> None:
        if not getattr(self.view_model, "session_revoked", False):
            return
        controller = getattr(self, "controller", None)
        if controller is not None and controller.stop():
            self._stop_requested = True

    def _render_device_controls(self, selected: str | None = None) -> None:
        if self._device_scan.active:
            self.device_endpoint.set(SCANNING_LABEL)
            self.device_menu.configure(values=[SCANNING_LABEL], state="disabled")
            self.connect_button.configure(state="disabled")
            self.scan_button.configure(state="disabled")
            return
        if not self._device_endpoints:
            self.device_endpoint.set(NO_DEVICES_LABEL)
            self.device_menu.configure(values=[NO_DEVICES_LABEL], state="disabled")
            self.connect_button.configure(state="disabled")
            self.scan_button.configure(state="normal")
            return
        current = self.device_endpoint.get()
        endpoint = selected or (
            current if current in self._device_endpoints else self._device_endpoints[0]
        )
        self.device_endpoint.set(endpoint)
        self.device_menu.configure(
            values=list(self._device_endpoints),
            state="normal",
        )
        self.connect_button.configure(state="normal")
        self.scan_button.configure(state="normal")

    def _device_selected(self, endpoint: str) -> None:
        if endpoint in self._device_endpoints:
            self.view_model.select_endpoint(endpoint)

    def _connect(self) -> None:
        try:
            endpoint = self.device_endpoint.get()
            candidate = self.view_model.candidate_for_endpoint(endpoint)
            self.view_model.connect_selected(candidate)
            AutoCOCApp._sync_runtime_controls(self)
        except Exception as error:
            messagebox.showerror("Kết nối thất bại", str(error))

    def _capture(self) -> None:
        try:
            image = Image.open(BytesIO(self.view_model.capture_preview()))
            image.thumbnail((700, 400))
            rendered = ctk.CTkImage(image, size=image.size)
            self.preview.configure(image=rendered, text="")
            self.preview.image = rendered
        except Exception as error:
            messagebox.showerror("Chụp màn hình thất bại", str(error))

    def _refresh_status(self) -> None:
        self._after_id = None
        if self._closed:
            return
        self._poll_device_scan()
        self.status_label.configure(text=f"MuMu: {self.view_model.status}")
        self.endpoint_label.configure(text=self.view_model.endpoint)
        self.resolution_label.configure(text=self.view_model.resolution)
        events = self.event_bus.drain(limit=MAX_EVENTS_PER_TICK)
        if events:
            for candidate in events:
                AutoCOCApp._apply_session_loot_event(self, candidate)
            AutoCOCApp._append_activity_lines(
                self,
                self.activity_journal.record(events),
            )
            latest = events[-1]
            event = (
                latest
                if latest.state is BotState.IDLE and latest.message == "Stopped"
                else next(
                    (
                        candidate
                        for candidate in reversed(events)
                        if candidate.state is BotState.ERROR
                    ),
                    latest,
                )
            )
            self._bot_state = event.state
            if event.state in {BotState.IDLE, BotState.ERROR}:
                self._start_requested = False
                self._stop_requested = False
            elif event.state is BotState.RUNNING:
                self._start_requested = False
            self.event_label.configure(
                text=f"Bot: {AutoCOCApp._format_event_message(event.message)}"
            )
        AutoCOCApp._sync_runtime_controls(self)
        self._schedule_refresh()

    def _reset_session_loot(self) -> None:
        for name in SESSION_LOOT_FIELDS:
            self.session_loot[name] = 0
        AutoCOCApp._render_session_loot(self)

    def _apply_session_loot_event(self, event: BotEvent) -> None:
        phase = event.details.get("phase")
        if phase == "run_started":
            AutoCOCApp._reset_session_loot(self)
            return
        if phase != "session_loot_updated":
            return
        for name in SESSION_LOOT_FIELDS:
            value = event.details.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                self.session_loot[name] = value
        AutoCOCApp._render_session_loot(self)

    def _render_session_loot(self) -> None:
        variables = getattr(self, "session_loot_variables", {})
        for name in SESSION_LOOT_FIELDS:
            variable = variables.get(name)
            if variable is not None:
                variable.set(AutoCOCApp._format_session_loot(self.session_loot[name]))

    @staticmethod
    def _format_session_loot(value: int) -> str:
        return f"{value:,}".replace(",", ".")

    @staticmethod
    def _format_event_message(message: str) -> str:
        if len(message) <= MAX_EVENT_MESSAGE_CHARS:
            return message
        return f"{message[: MAX_EVENT_MESSAGE_CHARS - 1]}…"

    def _schedule_refresh(self) -> None:
        if not self._closed:
            self._after_id = self.after(250, self._refresh_status)

    def _cancel_refresh(self) -> None:
        callback_id = self._after_id
        self._after_id = None
        if callback_id is not None:
            with suppress(TclError):
                self.after_cancel(callback_id)

    def destroy(self) -> None:
        if not self._begin_destroy():
            return
        super().destroy()

    def _begin_destroy(self) -> bool:
        if self._closed:
            return False
        self._closed = True
        self._cancel_device_scan_heartbeat()
        controller = getattr(self, "controller", None)
        if controller is not None:
            controller.stop()
            controller.join(2.0)
        self._device_scan.close()
        self._cancel_refresh()
        return True

    @staticmethod
    def _label_for_mode(mode: BotMode) -> str:
        return next(label for label, value in MODE_LABELS.items() if value is mode)

    @staticmethod
    def _label_for_resource(resource: WallResourceMode) -> str:
        return next(label for label, value in RESOURCE_LABELS.items() if value is resource)
