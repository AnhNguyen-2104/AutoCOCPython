"""Human-readable activity formatting and persistent daily journals."""

from __future__ import annotations

import stat
from collections import defaultdict
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from re import fullmatch
from typing import Any

from autococ.events import BotEvent, BotState

MAX_ACTIVITY_LINES = 500

_MAIN_VILLAGE_PHASES = {
    "home_verified": "Đã xác nhận làng chính",
    "waiting_army": "Đang chờ quân sẵn sàng",
    "matchmaking": "Đang tìm đối thủ",
    "army_review_confirmed": "Đã xác nhận quân đội",
    "opponent_resource_retry": "Tài nguyên chưa đọc được, đang đọc lại lần 2",
    "opponent_accepted": "Đối thủ đạt ngưỡng, chuẩn bị thả quân",
    "zoom_started": "Đang thu nhỏ bản đồ",
    "zoom_completed": "Đã thu nhỏ bản đồ",
    "battle_wait": "Đang chờ kết quả trận đấu",
    "returned_home": "Đã trở về làng",
}
_DEPLOYMENT_CATEGORIES = {
    "troops": "Đang thả quân",
    "siege": "Đang thả khí tài",
    "heroes": "Đang thả tướng",
    "spells": "Đang thả phép",
}
_POST_ZOOM_FAILURES = {
    "final_zoom_failed": "thu nhỏ cuối cùng thất bại",
    "post_zoom_capture_failed": "chụp màn hình sau thu nhỏ thất bại",
    "post_zoom_recognition_failed": "nhận diện sau thu nhỏ thất bại",
    "post_zoom_scene_failed": "xác nhận cảnh sau thu nhỏ thất bại",
    "post_zoom_decode_failed": "giải mã ảnh sau thu nhỏ thất bại",
}
_CONTROLLER_MESSAGES = {
    "Paused": "Đã tạm dừng",
    "Resumed": "Đã tiếp tục",
    "Stopping": "Đang dừng",
    "Stopped": "Đã dừng",
}
_LOG_FILE_PATTERN = r"autococ-(\d{4}-\d{2}-\d{2})\.log"
_DEPLOYMENT_ICON_PREFIX = "Missing or low-confidence deployment icon: "
_WRAPPED_DEPLOYMENT_ICON_PREFIX = (
    "Validated deployment could not be executed: " + _DEPLOYMENT_ICON_PREFIX
)


def format_activity_event(
    event: BotEvent,
    *,
    local_timezone: tzinfo,
) -> str:
    """Format an immutable bot event as one complete, local-time display line."""
    local_time = event.created_at.astimezone(local_timezone)
    level = "ERROR" if event.state is BotState.ERROR else "INFO"
    body = _format_event_body(event)
    if event.state is BotState.ERROR:
        body = _redact_technical_error(body)
    body = _redact_adb_output(body).replace("\r", " ").replace("\n", " ")
    return f"[{local_time:%H:%M:%S}] {level:<5} {body}"


class ActivityJournal:
    """Append bot events to local-date UTF-8 files without interrupting the bot."""

    def __init__(
        self,
        base_dir: Path,
        *,
        retain_days: int = 7,
        local_timezone: tzinfo | None = None,
    ) -> None:
        if retain_days < 1:
            raise ValueError("retain_days must be positive")
        self.log_dir = base_dir / "logs"
        self._retain_days = retain_days
        self._local_timezone = local_timezone or timezone(
            timedelta(hours=7), "Asia/Ho_Chi_Minh"
        )
        self._last_error: str | None = None

    def record(self, events: Iterable[BotEvent]) -> tuple[str, ...]:
        """Format and append events, returning a non-fatal warning on a new I/O error."""
        materialized_events = tuple(events)
        lines = tuple(
            format_activity_event(event, local_timezone=self._local_timezone)
            for event in materialized_events
        )
        grouped_lines: defaultdict[date, list[str]] = defaultdict(list)
        for event, line in zip(materialized_events, lines, strict=True):
            grouped_lines[event.created_at.astimezone(self._local_timezone).date()].append(line)

        try:
            self._reject_linked_log_root()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._reject_linked_log_root()
            for local_date, date_lines in grouped_lines.items():
                path = self.log_dir / f"autococ-{local_date:%Y-%m-%d}.log"
                with path.open("a", encoding="utf-8", newline="\n") as log_file:
                    log_file.write("\n".join(date_lines) + "\n")
            self._remove_expired_files()
        except OSError as error:
            fingerprint = str(error)
            if fingerprint != self._last_error:
                self._last_error = fingerprint
                return (*lines, f"Cảnh báo nhật ký hoạt động: {fingerprint}")
            return lines

        self._last_error = None
        return lines

    def _reject_linked_log_root(self) -> None:
        if self.log_dir.is_symlink() or self.log_dir.is_junction():
            raise OSError("Linked or reparse-point log directory is not allowed")
        try:
            attributes = getattr(self.log_dir.lstat(), "st_file_attributes", 0)
        except FileNotFoundError:
            return
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if attributes & reparse_flag:
            raise OSError("Linked or reparse-point log directory is not allowed")

    def _remove_expired_files(self) -> None:
        oldest_kept_date = datetime.now(self._local_timezone).date() - timedelta(
            days=self._retain_days - 1
        )
        for path in self.log_dir.iterdir():
            if path.is_symlink() or not path.is_file():
                continue
            match = fullmatch(_LOG_FILE_PATTERN, path.name)
            if match is None:
                continue
            try:
                file_date = date.fromisoformat(match.group(1))
            except ValueError:
                continue
            if file_date < oldest_kept_date:
                path.unlink()


def _format_event_body(event: BotEvent) -> str:
    message = event.message
    for prefix in (_WRAPPED_DEPLOYMENT_ICON_PREFIX, _DEPLOYMENT_ICON_PREFIX):
        if message.startswith(prefix):
            return "Không thể thả quân: không nhận diện được biểu tượng " + message.removeprefix(
                prefix
            )
    if message == "Main Village deployment_started":
        return _format_deployment(event.details)
    if message == "Main Village deployment_category":
        category = event.details.get("category")
        if isinstance(category, str) and category in _DEPLOYMENT_CATEGORIES:
            return _DEPLOYMENT_CATEGORIES[category]
    if message == "Main Village opponent_skipped":
        skips = event.details.get("skips", "?")
        return f"Bỏ qua đối thủ lần {skips}: {_format_resources(event.details)}"
    if message == "Main Village opponent_accepted":
        return f"{_MAIN_VILLAGE_PHASES['opponent_accepted']}: {_format_resources(event.details)}"
    if message.startswith("Main Village "):
        phase = message.removeprefix("Main Village ")
        if phase == "run_started":
            return (
                "Chế độ: 1 trận rồi dừng"
                if event.details.get("one_battle") is True
                else "Chế độ: chạy liên tục"
            )
        if phase == "spell_rescan_started":
            return "Đang quét lại phép"
        if phase == "spell_detected":
            return (
                "Đã nhận diện phép "
                f"{event.details.get('spell_name', '?')}, lần thả "
                f"{_format_resource(event.details.get('drop_number'))}"
            )
        if phase == "spell_slots_depleted":
            return f"Đã thả hết {_format_resource(event.details.get('drop_count'))} phép"
        if phase == "hero_ability_wait":
            return (
                "Chờ "
                f"{_format_seconds(event.details.get('seconds'))} "
                "trước khi kích hoạt kỹ năng tướng"
            )
        if phase == "hero_ability_completed":
            return (
                "Đã kích hoạt kỹ năng "
                f"{_format_resource(event.details.get('activated'))} tướng, bỏ qua "
                f"{_format_resource(event.details.get('skipped'))} tướng"
            )
        if phase == "deployment_safety_failed":
            return "Dừng an toàn khi thả quân"
        if phase == "session_loot_updated":
            return (
                "Tài nguyên phiên: "
                f"Vàng {_format_resource(event.details.get('gold'))}; "
                f"Dầu {_format_resource(event.details.get('elixir'))}; "
                f"Dầu đen {_format_resource(event.details.get('dark_elixir'))}; "
                "hoàn thành "
                f"{_format_resource(event.details.get('completed_battles'))} trận"
            )
        if phase == "result_loot_unreadable":
            return "Không đọc được tài nguyên sau trận; không cộng vào phiên"
        if phase.startswith("u2_"):
            return _format_u2_stage(phase, event.details)
        if phase == "post_zoom_confirmed":
            return (
                "Đã xác nhận cảnh sau thu nhỏ trên thiết bị "
                f"{event.details.get('serial', '?')}: {event.details.get('scene', '?')}"
            )
        if phase in _POST_ZOOM_FAILURES:
            return (
                f"Dừng an toàn: {_POST_ZOOM_FAILURES[phase]} trên thiết bị "
                f"{event.details.get('serial', '?')}"
            )
        if phase in _MAIN_VILLAGE_PHASES:
            return _MAIN_VILLAGE_PHASES[phase]
    if message in _CONTROLLER_MESSAGES:
        return _CONTROLLER_MESSAGES[message]
    if message.startswith("Started "):
        return "Đã bắt đầu " + message.removeprefix("Started ")
    return _format_unknown(message, event.details)


def _format_resources(details: dict[str, Any]) -> str:
    resources = (
        ("Vàng", "gold", "min_gold"),
        ("Dầu", "elixir", "min_elixir"),
        ("Dầu đen", "dark_elixir", "min_dark_elixir"),
    )
    values = [
        f"{label} {_format_resource(details.get(value))}/{_format_resource(details.get(minimum))}"
        for label, value, minimum in resources
    ]
    if "min_gold_elixir_sum" in details:
        total = _sum_resources(details.get("gold"), details.get("elixir"))
        values.append(
            "Tổng vàng+dầu "
            f"{_format_resource(total)}/{_format_resource(details.get('min_gold_elixir_sum'))}"
        )
    if "resource_confidence" in details:
        confidence = details["resource_confidence"]
        if isinstance(confidence, (float, int)):
            values.append(f"độ tin cậy {confidence:.0%}")
    return "; ".join(values)


def _format_deployment(details: dict[str, Any]) -> str:
    combo = details.get("combo", "không xác định")
    direction = details.get("direction", "không xác định")
    return f"Kiểm tra thả quân: combo {combo}, hướng {direction}"


def _format_u2_stage(phase: str, details: dict[str, Any]) -> str:
    serial = details.get("serial", "?")
    attempt = details.get("attempt", "?")
    context = f"trên thiết bị {serial}, lần {attempt}"
    if phase == "u2_connection_starting":
        return f"Đang kết nối uiautomator2 {context}"
    if phase == "u2_connection_completed":
        return (
            f"Đã kết nối uiautomator2 {context}, "
            f"{_format_milliseconds(details.get('elapsed_ms'))}"
        )
    if phase == "u2_attempt_starting":
        return f"Bắt đầu thu nhỏ {context}"
    if phase == "u2_attempt_completed":
        return (
            f"Thu nhỏ thành công {context}, "
            f"{_format_milliseconds(details.get('elapsed_ms'))}"
        )
    if phase == "u2_attempt_failed":
        return (
            f"Thu nhỏ thất bại {context}, "
            f"{_format_milliseconds(details.get('elapsed_ms'))}"
        )
    return _format_unknown(f"Main Village {phase}", details)


def _format_milliseconds(value: object) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        rendered = f"{float(value):.3f}".rstrip("0").rstrip(".")
        return f"{rendered} ms"
    return "? ms"


def _format_unknown(message: str, details: dict[str, Any]) -> str:
    if not details:
        return message
    fields = "; ".join(f"{key}={details[key]}" for key in sorted(details))
    return f"{message}: {fields}"


def _redact_adb_output(body: str) -> str:
    marker = "ADB command failed:"
    if marker not in body:
        return body
    prefix, _, _raw_output = body.partition(marker)
    return f"{prefix}Lệnh ADB thất bại"


def _redact_technical_error(body: str) -> str:
    normalized = body.casefold()
    if "adb" in normalized:
        if any(
            marker in normalized for marker in ("screencap", "capture", "screenshot", "png data")
        ):
            return "Không thể chụp màn hình thiết bị; bot đã dừng an toàn"
        return "Lệnh ADB thất bại"
    if any(marker in normalized for marker in ("ocr", "digit recognition", "template recognition")):
        return "Không thể đọc thông tin trên màn hình; bot đã dừng an toàn"
    if "cv2.error" in normalized or "opencv" in normalized:
        return "Không thể xử lý hình ảnh; bot đã dừng an toàn"
    if any(
        marker in normalized
        for marker in (
            "adb screencap",
            "screencap",
            "screen capture",
            "capture",
            "screenshot",
            "png data",
        )
    ):
        return "Không thể chụp màn hình thiết bị; bot đã dừng an toàn"
    return body


def _format_resource(value: object) -> str:
    if value is None:
        return "không đọc được"
    if isinstance(value, int):
        return f"{value:,}".replace(",", ".")
    return str(value)


def _format_seconds(value: object) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:g} giây"
    return "? giây"


def _sum_resources(first: object, second: object) -> int | None:
    if isinstance(first, int) and isinstance(second, int):
        return first + second
    return None


__all__ = ["ActivityJournal", "MAX_ACTIVITY_LINES", "format_activity_event"]
