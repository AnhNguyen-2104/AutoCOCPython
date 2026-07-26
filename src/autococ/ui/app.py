from contextlib import suppress
from io import BytesIO
from tkinter import TclError, messagebox

import customtkinter as ctk  # type: ignore[import-untyped]
from PIL import Image
from pydantic import ValidationError

from autococ.controller import BotController
from autococ.domain import BotMode, WallResourceMode
from autococ.events import BotState, EventBus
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
SCANNING_LABEL = "Đang quét…"
NO_DEVICES_LABEL = "Không tìm thấy MuMu online"


class AutoCOCApp(ctk.CTk):  # type: ignore[misc]
    def __init__(
        self,
        view_model: DashboardViewModel,
        controller: BotController,
        event_bus: EventBus,
    ) -> None:
        super().__init__()
        self.view_model = view_model
        self.controller = controller
        self.event_bus = event_bus
        self._closed = False
        self._after_id: str | None = None
        self._device_endpoints: tuple[str, ...] = ()
        self._device_scan = DeviceScanCoordinator(self.view_model.refresh_online_devices)
        self.resource_variables: dict[str, ctk.StringVar] = {}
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
        self._start_device_scan()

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
        ctk.CTkButton(header, text="Dừng", fg_color="#b83232", state="disabled").pack(
            side="right", padx=6
        )
        ctk.CTkButton(header, text="Tạm dừng", state="disabled").pack(side="right", padx=6)
        ctk.CTkButton(header, text="Bắt đầu", state="disabled").pack(side="right", padx=6)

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
        if mode is not BotMode.CLAN_GAMES:
            self._build_wall_settings(settings, mode)
        else:
            ctk.CTkLabel(settings, text="Cài đặt Trò chơi Hội đang dùng cấu hình mặc định.").pack(
                padx=12, pady=12
            )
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
        self._render_device_controls()

    def _build_monitor(self) -> None:
        monitor = ctk.CTkFrame(self.page)
        monitor.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        ctk.CTkLabel(monitor, text="Giám sát", font=("", 18, "bold")).pack(
            anchor="w", padx=12, pady=10
        )
        self.preview = ctk.CTkLabel(
            monitor,
            text="Kết nối MuMuPlayer để xem màn hình",
            width=600,
            height=340,
        )
        self.preview.pack(fill="both", expand=True, padx=12, pady=12)
        ctk.CTkButton(monitor, text="Chụp màn hình", command=self._capture).pack(pady=10)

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

    def _mode_changed(self, label: str) -> None:
        self.view_model.set_mode(MODE_LABELS[label])
        self._render_mode_page()

    def _start_device_scan(self) -> None:
        if self._closed or not self._device_scan.start():
            return
        self.device_endpoint.set(SCANNING_LABEL)
        self.device_menu.configure(values=[SCANNING_LABEL], state="disabled")
        self.connect_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")

    def _poll_device_scan(self) -> None:
        result = self._device_scan.poll()
        if result is not None:
            self._apply_device_scan_result(result)

    def _apply_device_scan_result(self, result: DeviceScanResult) -> None:
        if self._closed:
            return
        current = self.device_endpoint.get()
        if current in {SCANNING_LABEL, NO_DEVICES_LABEL}:
            current = ""
        if result.error is not None:
            self._device_endpoints = ()
            self.view_model.apply_online_devices([], current_endpoint=None)
            self._render_device_controls()
            messagebox.showerror("Quét MuMu thất bại", str(result.error))
            return

        candidates = list(result.candidates)
        selected = self.view_model.apply_online_devices(
            candidates,
            current_endpoint=current or None,
        )
        self._device_endpoints = tuple(candidate.endpoint for candidate in candidates)
        self._render_device_controls(selected)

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
            event = next(
                (
                    candidate
                    for candidate in reversed(events)
                    if candidate.state is BotState.ERROR
                ),
                events[-1],
            )
            self.event_label.configure(text=f"Bot: {event.message}")
        self._schedule_refresh()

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
        self._device_scan.close()
        self._cancel_refresh()
        return True

    @staticmethod
    def _label_for_mode(mode: BotMode) -> str:
        return next(label for label, value in MODE_LABELS.items() if value is mode)

    @staticmethod
    def _label_for_resource(resource: WallResourceMode) -> str:
        return next(label for label, value in RESOURCE_LABELS.items() if value is resource)
