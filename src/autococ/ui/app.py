from contextlib import suppress
from io import BytesIO
from tkinter import TclError, messagebox

import customtkinter as ctk  # type: ignore[import-untyped]
from PIL import Image
from pydantic import ValidationError

from autococ.controller import BotController
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import select_mumu_candidate
from autococ.events import BotState, EventBus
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
        ctk.CTkButton(header, text="Kết nối", command=self._connect).pack(side="right", padx=18)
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
            text="Endpoint ADB thủ công (dự phòng)",
            font=("", 17, "bold"),
        ).pack(anchor="w", padx=12, pady=10)
        ctk.CTkLabel(
            section,
            text="Nhập host:port khi AutoCOC không tự xác định được MuMuPlayer.",
        ).pack(anchor="w", padx=12, pady=4)
        self.manual_adb_endpoint = ctk.StringVar(
            value=self.view_model.config.manual_adb_endpoint or ""
        )
        endpoint_entry = ctk.CTkEntry(
            section,
            textvariable=self.manual_adb_endpoint,
            placeholder_text="127.0.0.1:7555",
        )
        endpoint_entry.pack(fill="x", padx=12, pady=10)
        endpoint_entry.bind("<FocusOut>", self._save_manual_adb_endpoint)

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

    def _save_manual_adb_endpoint(self, event: object | None = None) -> None:
        del event
        self.view_model.set_manual_adb_endpoint(self.manual_adb_endpoint.get())

    def _mode_changed(self, label: str) -> None:
        self.view_model.set_mode(MODE_LABELS[label])
        self._render_mode_page()

    def _connect(self) -> None:
        try:
            candidates = self.view_model.refresh_devices()
            if not candidates:
                raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
            self.view_model.connect_selected(select_mumu_candidate(candidates))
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
        self._cancel_refresh()
        return True

    @staticmethod
    def _label_for_mode(mode: BotMode) -> str:
        return next(label for label, value in MODE_LABELS.items() if value is mode)

    @staticmethod
    def _label_for_resource(resource: WallResourceMode) -> str:
        return next(label for label, value in RESOURCE_LABELS.items() if value is resource)
