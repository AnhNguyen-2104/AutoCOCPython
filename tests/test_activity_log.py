import os
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from autococ.activity_log import ActivityJournal, format_activity_event
from autococ.adb.runner import AdbRunner, CommandResult
from autococ.controller import BotController
from autococ.domain import BotMode
from autococ.events import BotEvent, BotState, EventBus

VIETNAM = timezone(timedelta(hours=7))


def _event(
    message: str,
    *,
    created_at: datetime = datetime(2026, 7, 31, 5, 41, 2, tzinfo=UTC),
    state: BotState = BotState.RUNNING,
    details: dict[str, object] | None = None,
) -> BotEvent:
    return BotEvent(
        state=state,
        message=message,
        details={} if details is None else details,
        created_at=created_at,
    )


def test_formats_known_main_village_resource_and_deployment_events_in_vietnamese() -> None:
    accepted = _event(
        "Main Village opponent_accepted",
        details={
            "gold": 1_573_444,
            "elixir": 1_245_197,
            "dark_elixir": 20_329,
            "min_gold": 500_000,
            "min_elixir": 500_000,
            "min_dark_elixir": 100,
            "min_gold_elixir_sum": 1_000_000,
            "resource_confidence": 0.96,
        },
    )

    line = format_activity_event(accepted, local_timezone=VIETNAM)

    assert line.startswith("[12:41:02] INFO")
    assert "Đối thủ đạt ngưỡng" in line
    assert "1.573.444/500.000" in line
    assert "20.329/100" in line

    deployment = _event(
        "Main Village deployment_started",
        details={"combo": "electro_dragon", "direction": "top_left"},
    )
    deployment_line = format_activity_event(deployment, local_timezone=VIETNAM)
    assert "combo electro_dragon" in deployment_line
    assert "hướng top_left" in deployment_line


def test_formats_zoom_and_deployment_category_phases_in_vietnamese() -> None:
    assert "Đang thu nhỏ bản đồ" in format_activity_event(
        _event(
            "Main Village zoom_started",
            details={"serial": "127.0.0.1:16384"},
        ),
        local_timezone=UTC,
    )
    assert "Đã thu nhỏ bản đồ" in format_activity_event(
        _event(
            "Main Village zoom_completed",
            details={"serial": "127.0.0.1:16384"},
        ),
        local_timezone=UTC,
    )

    expected = {
        "troops": "Đang thả quân",
        "siege": "Đang thả khí tài",
        "heroes": "Đang thả tướng",
        "spells": "Đang thả phép",
    }
    for category, vietnamese in expected.items():
        assert vietnamese in format_activity_event(
            _event(
                "Main Village deployment_category",
                details={"category": category},
            ),
            local_timezone=UTC,
        )


@pytest.mark.parametrize(
    ("phase", "details", "expected_parts"),
    [
        (
            "u2_connection_starting",
            {"serial": "127.0.0.1:16384", "attempt": 1},
            ("Đang kết nối uiautomator2", "127.0.0.1:16384", "lần 1"),
        ),
        (
            "u2_connection_completed",
            {"serial": "127.0.0.1:16384", "attempt": 1, "elapsed_ms": 18.0},
            ("Đã kết nối uiautomator2", "127.0.0.1:16384", "lần 1", "18 ms"),
        ),
        (
            "u2_attempt_starting",
            {"serial": "127.0.0.1:16384", "attempt": 2},
            ("Bắt đầu thu nhỏ", "127.0.0.1:16384", "lần 2"),
        ),
        (
            "u2_attempt_completed",
            {"serial": "127.0.0.1:16384", "attempt": 2, "elapsed_ms": 32.5},
            ("Thu nhỏ thành công", "127.0.0.1:16384", "lần 2", "32.5 ms"),
        ),
        (
            "u2_attempt_failed",
            {"serial": "127.0.0.1:16384", "attempt": 2, "elapsed_ms": 41.0},
            ("Thu nhỏ thất bại", "127.0.0.1:16384", "lần 2", "41 ms"),
        ),
    ],
)
def test_formats_all_structured_u2_stages_with_serial_attempt_and_timing(
    phase: str,
    details: dict[str, object],
    expected_parts: tuple[str, ...],
) -> None:
    line = format_activity_event(
        _event(f"Main Village {phase}", details={"phase": phase, **details}),
        local_timezone=UTC,
    )

    assert all(part in line for part in expected_parts)


@pytest.mark.parametrize(
    ("phase", "expected_stage"),
    [
        ("final_zoom_failed", "thu nhỏ cuối cùng thất bại"),
        ("post_zoom_capture_failed", "chụp màn hình sau thu nhỏ thất bại"),
        ("post_zoom_recognition_failed", "nhận diện sau thu nhỏ thất bại"),
        ("post_zoom_scene_failed", "xác nhận cảnh sau thu nhỏ thất bại"),
        ("post_zoom_decode_failed", "giải mã ảnh sau thu nhỏ thất bại"),
    ],
)
def test_formats_post_zoom_failure_stages_in_vietnamese(
    phase: str,
    expected_stage: str,
) -> None:
    line = format_activity_event(
        _event(
            f"Main Village {phase}",
            state=BotState.ERROR,
            details={"phase": phase, "serial": "127.0.0.1:16384"},
        ),
        local_timezone=UTC,
    )

    assert line.startswith("[05:41:02] ERROR")
    assert expected_stage in line
    assert "127.0.0.1:16384" in line


def test_formats_successful_post_zoom_confirmation_with_scene_and_serial() -> None:
    line = format_activity_event(
        _event(
            "Main Village post_zoom_confirmed",
            details={
                "phase": "post_zoom_confirmed",
                "serial": "127.0.0.1:16384",
                "scene": "opponent",
            },
        ),
        local_timezone=UTC,
    )

    assert "Đã xác nhận cảnh sau thu nhỏ" in line
    assert "127.0.0.1:16384" in line
    assert "opponent" in line


def test_formats_skipped_opponents_without_mutating_details() -> None:
    details: dict[str, object] = {
        "skips": 3,
        "gold": 400_000,
        "elixir": None,
        "dark_elixir": 50,
        "min_gold": 500_000,
        "min_elixir": 500_000,
        "min_dark_elixir": 100,
    }
    event = _event("Main Village opponent_skipped", details=details)

    line = format_activity_event(event, local_timezone=VIETNAM)

    assert "lần 3" in line
    assert "400.000/500.000" in line
    assert "không đọc được/500.000" in line
    assert "50/100" in line
    assert details["elixir"] is None
    assert event.details == details


def test_formats_opponent_resource_retry_in_vietnamese() -> None:
    line = format_activity_event(
        _event(
            "Main Village opponent_resource_retry",
            details={"phase": "opponent_resource_retry"},
        ),
        local_timezone=UTC,
    )

    assert line == "[05:41:02] INFO  Tài nguyên chưa đọc được, đang đọc lại lần 2"


@pytest.mark.parametrize(
    ("phase", "details", "expected", "forbidden"),
    [
        ("run_started", {"one_battle": True}, "Chế độ: 1 trận rồi dừng", ()),
        ("run_started", {"one_battle": False}, "Chế độ: chạy liên tục", ()),
        ("spell_rescan_started", {}, "Đang quét lại phép", ()),
        (
            "spell_detected",
            {"spell_name": "haste_spell.png", "drop_number": 2},
            "Đã nhận diện phép haste_spell.png, lần thả 2",
            (),
        ),
        ("spell_slots_depleted", {"drop_count": 3}, "Đã thả hết 3 phép", ()),
        ("hero_ability_wait", {"seconds": 2}, "Chờ 2 giây trước khi kích hoạt kỹ năng tướng", ()),
        (
            "hero_ability_completed",
            {"activated": 2, "skipped": 1},
            "Đã kích hoạt kỹ năng 2 tướng, bỏ qua 1 tướng",
            (),
        ),
        (
            "deployment_safety_failed",
            {"reason": "cv2.error: OCR/ADB internals"},
            "Dừng an toàn khi thả quân",
            ("cv2.error", "OCR", "ADB"),
        ),
        (
            "session_loot_updated",
            {
                "gold": 1_234_567,
                "elixir": 98_765,
                "dark_elixir": 432,
                "completed_battles": 2,
            },
            "Tài nguyên phiên: Vàng 1.234.567; Dầu 98.765; Dầu đen 432; hoàn thành 2 trận",
            (),
        ),
        (
            "result_loot_unreadable",
            {},
            "Không đọc được tài nguyên sau trận; không cộng vào phiên",
            (),
        ),
    ],
)
def test_formats_new_main_village_phases_in_vietnamese(
    phase: str,
    details: dict[str, object],
    expected: str,
    forbidden: tuple[str, ...],
) -> None:
    line = format_activity_event(
        _event(f"Main Village {phase}", details={"phase": phase, **details}),
        local_timezone=UTC,
    )

    assert expected in line
    assert all(value not in line for value in forbidden)


def test_formats_errors_without_truncation_and_keeps_unknown_messages_visible() -> None:
    error = _event(
        "Missing or low-confidence deployment icon: dragon.png\nRetry manually",
        state=BotState.ERROR,
    )
    error_line = format_activity_event(error, local_timezone=VIETNAM)

    assert error_line.startswith("[12:41:02] ERROR")
    assert (
        "Không thể thả quân: không nhận diện được biểu tượng dragon.png Retry manually"
        in error_line
    )
    assert len(error_line) > 40
    assert "\n" not in error_line

    unknown = _event("Future event", details={"zeta": 2, "alpha": "one"})
    assert format_activity_event(unknown, local_timezone=VIETNAM).endswith(
        "Future event: alpha=one; zeta=2"
    )


@pytest.mark.parametrize(
    ("raw_message", "safe_message"),
    [
        (
            "ADB screencap did not return PNG data",
            "Không thể chụp màn hình thiết bị; bot đã dừng an toàn",
        ),
        (
            "ADB capture exception: SECRET",
            "Không thể chụp màn hình thiết bị; bot đã dừng an toàn",
        ),
        ("cv2.error: assertion failed SECRET", "Không thể xử lý hình ảnh; bot đã dừng an toàn"),
        (
            "OpenCV image decode exception: SECRET",
            "Không thể xử lý hình ảnh; bot đã dừng an toàn",
        ),
        (
            "OCR digit/template recognition exception: SECRET",
            "Không thể đọc thông tin trên màn hình; bot đã dừng an toàn",
        ),
    ],
)
def test_controller_errors_redact_raw_capture_cv_and_ocr_exceptions(
    raw_message: str,
    safe_message: str,
) -> None:
    line = format_activity_event(
        _event(raw_message, state=BotState.ERROR),
        local_timezone=VIETNAM,
    )

    assert safe_message in line
    assert raw_message not in line
    assert "SECRET" not in line


def test_controller_error_keeps_safe_non_technical_message_visible() -> None:
    line = format_activity_event(
        _event("Không tìm thấy làng chính", state=BotState.ERROR),
        local_timezone=VIETNAM,
    )

    assert line.endswith("Không tìm thấy làng chính")


@pytest.mark.parametrize(
    "raw_message",
    [
        "ADB connection exception: SECRET",
        "adb command failed: SECRET",
        "AdB transport timeout: SECRET",
        "aDb daemon unavailable: SECRET",
    ],
)
def test_controller_errors_redact_every_adb_variant_without_raw_suffix(
    raw_message: str,
) -> None:
    line = format_activity_event(
        _event(raw_message, state=BotState.ERROR),
        local_timezone=VIETNAM,
    )

    assert line.endswith("Lệnh ADB thất bại")
    assert raw_message not in line
    assert "SECRET" not in line


def test_formats_wrapped_deployment_safety_cause_without_truncation() -> None:
    message = (
        "Validated deployment could not be executed: "
        "Missing or low-confidence deployment icon: dragon.png\nRetry manually"
    )

    line = format_activity_event(_event(message, state=BotState.ERROR), local_timezone=VIETNAM)

    assert line == (
        "[12:41:02] ERROR Không thể thả quân: "
        "không nhận diện được biểu tượng dragon.png Retry manually"
    )
    assert "Validated deployment could not be executed" not in line
    assert "..." not in line


@pytest.mark.parametrize("raw_channel", ["stdout", "stderr"])
def test_journal_redacts_raw_adb_output_without_changing_controller_event(
    tmp_path: Path,
    raw_channel: str,
) -> None:
    secret = f"{raw_channel.upper()}_SECRET"
    raw_output = f"{secret}\nraw second line"

    def execute(_args: list[str], _timeout: float) -> CommandResult:
        return CommandResult(
            returncode=1,
            stdout=raw_output if raw_channel == "stdout" else "",
            stderr=raw_output if raw_channel == "stderr" else "",
        )

    events = EventBus()
    controller = BotController(events)
    runner = AdbRunner(Path("fake-adb"), execute=execute)
    controller.start(
        BotMode.MAIN_VILLAGE,
        lambda _mode, _token: runner.connect("127.0.0.1:7555"),
    )
    controller.join(timeout=1)
    recorded_events = events.drain()
    controller_error = next(event for event in recorded_events if event.state is BotState.ERROR)
    assert controller_error.message == f"ADB command failed: {raw_output}"

    journal = ActivityJournal(tmp_path, local_timezone=VIETNAM)
    lines = journal.record(recorded_events)
    persisted = next(journal.log_dir.glob("autococ-*.log")).read_text(encoding="utf-8")

    for output in (secret, "raw second line"):
        assert output not in "\n".join(lines)
        assert output not in persisted
    assert any("ADB" in line and "thất bại" in line for line in lines)


def test_record_appends_daily_utf8_lines_in_event_order(tmp_path: Path) -> None:
    journal = ActivityJournal(tmp_path, local_timezone=VIETNAM)
    first = _event("Started main_village")
    second = _event("Paused", created_at=datetime(2026, 7, 31, 6, 0, tzinfo=UTC))

    lines = journal.record([first, second])

    log_file = tmp_path / "logs" / "autococ-2026-07-31.log"
    assert lines == tuple(log_file.read_text(encoding="utf-8").splitlines())
    assert "Đã bắt đầu main_village" in lines[0]
    assert "Đã tạm dừng" in lines[1]


def test_record_splits_events_across_local_dates(tmp_path: Path) -> None:
    journal = ActivityJournal(tmp_path, local_timezone=VIETNAM)
    first = _event("first", created_at=datetime(2026, 7, 31, 16, 59, 59, tzinfo=UTC))
    second = _event("second", created_at=datetime(2026, 7, 31, 17, 0, tzinfo=UTC))

    journal.record([first, second])

    assert (tmp_path / "logs" / "autococ-2026-07-31.log").read_text(encoding="utf-8").endswith(
        "first\n"
    )
    assert (tmp_path / "logs" / "autococ-2026-08-01.log").read_text(encoding="utf-8").endswith(
        "second\n"
    )


def test_record_keeps_only_recent_matching_regular_files(tmp_path: Path) -> None:
    journal = ActivityJournal(tmp_path, local_timezone=VIETNAM)
    journal.log_dir.mkdir(parents=True)
    today = datetime.now(VIETNAM).date()
    dated_files = [
        journal.log_dir / f"autococ-{today - timedelta(days=offset):%Y-%m-%d}.log"
        for offset in range(8)
    ]
    for path in dated_files:
        path.write_text("old\n", encoding="utf-8")
    unrelated = journal.log_dir / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")
    malformed = journal.log_dir / "autococ-not-a-date.log"
    malformed.write_text("keep", encoding="utf-8")
    directory = journal.log_dir / "autococ-2000-01-01.log"
    directory.mkdir()
    symlink = journal.log_dir / "autococ-2000-01-02.log"
    try:
        symlink.symlink_to(unrelated)
    except OSError:
        symlink = None

    journal.record([_event("current")])

    assert not dated_files[-1].exists()
    assert all(path.exists() for path in dated_files[:-1])
    assert unrelated.exists()
    assert malformed.exists()
    assert directory.is_dir()
    if symlink is not None:
        assert symlink.is_symlink()


def test_record_rejects_linked_log_root_without_touching_external_files(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    external_dir = tmp_path / "external"
    base_dir.mkdir()
    external_dir.mkdir()
    external_log = external_dir / "autococ-2000-01-01.log"
    external_log.write_text("must remain\n", encoding="utf-8")
    linked_log_dir = base_dir / "logs"
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked_log_dir), str(external_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert linked_log_dir.is_junction()
    else:
        linked_log_dir.symlink_to(external_dir, target_is_directory=True)
        assert linked_log_dir.is_symlink()

    try:
        journal = ActivityJournal(base_dir, local_timezone=VIETNAM)
        lines = journal.record([_event("must stay visible")])

        assert len(lines) == 2
        assert "Cảnh báo nhật ký hoạt động" in lines[-1]
        assert external_log.read_text(encoding="utf-8") == "must remain\n"
        assert list(external_dir.iterdir()) == [external_log]
    finally:
        if os.name == "nt":
            linked_log_dir.rmdir()
        else:
            linked_log_dir.unlink()


def test_rejects_non_positive_retention(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="retain_days"):
        ActivityJournal(tmp_path, retain_days=0)


def test_defaults_to_a_zone_aware_vietnam_timezone(tmp_path: Path) -> None:
    journal = ActivityJournal(tmp_path)

    line = journal.record([_event("default timezone")])[0]

    assert line.startswith("[12:41:02] INFO")
    assert journal._local_timezone.tzname(None) == "Asia/Ho_Chi_Minh"


def test_record_reports_new_filesystem_errors_once_and_resets_after_success(tmp_path: Path) -> None:
    journal = ActivityJournal(tmp_path, local_timezone=VIETNAM)
    journal.log_dir.write_text("not a directory", encoding="utf-8")
    event = _event("still visible")

    first = journal.record([event])
    second = journal.record([event])

    assert len(first) == 2
    assert "Cảnh báo nhật ký hoạt động" in first[-1]
    assert second == (first[0],)

    journal.log_dir.unlink()
    assert journal.record([event]) == (first[0],)
    log_file = next(journal.log_dir.glob("autococ-*.log"))
    log_file.unlink()
    journal.log_dir.rmdir()
    journal.log_dir.write_text("not a directory", encoding="utf-8")

    assert len(journal.record([event])) == 2
